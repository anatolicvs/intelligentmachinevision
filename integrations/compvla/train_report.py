"""Facts of one CompVLA training run as JSON and one figure (ours): loss, speed, GPU memory, checkpoint sizes.

    $COMPVLA_HOME/venv/bin/python integrations/compvla/train_report.py --run full --task Erase

Reads the files that slurms/compvla_train.sh writes below $COMPVLA_HOME/train_results/<run>/:
  logs/<Task>_<job>.log   output of the official train.py; our job script puts a Unix time in front of each line
  logs/<Task>_<job>.gpu   indices of the GPUs that trained the task in that job, with commas
  logs/gpu_<job>.csv      seconds, GPU index, MiB in use, load in percent
  <Task>/checkpoints/     the saved checkpoints
Writes integrations/compvla/results/train_<run>_<task>.json and figures/train_<run>_<task>.png.
The JSON file holds no absolute path and no host name.

A log line of LeRobot looks like this (lerobot/utils/logging_utils.py, MetricsTracker.__str__):
  INFO 2026-11-30 12:00:00 ot_train.py:441 step:2K smpl:64K ep:198 epch:1.98 loss:0.045 grdn:0.412 lr:2.5e-05 updt_s:0.912 data_s:0.004
LeRobot rounds the step ("2K"). So this tool counts the lines: line i of a job is step start + i * log_freq.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
LINE = re.compile(r"^(?P<time>\d+\.\d+) .*\bstep:(?P<step>[\d.]+[KMB]?) .*\bloss:(?P<loss>[-\d.eE+na]+) grdn:(?P<grad>[-\d.eE+na]+) "
                  r"lr:(?P<lr>[-\d.eE+]+) updt_s:(?P<update>[\d.]+) data_s:(?P<data>[\d.]+)")
SCALE = {"K": 1e3, "M": 1e6, "B": 1e9}


def rounded_step(text: str) -> float:
    """The step as LeRobot prints it: "950", "2K", "1M"."""
    return float(text[:-1]) * SCALE[text[-1]] if text[-1] in SCALE else float(text)


def parse_log(lines, log_freq: int, save_freq: int) -> list[dict]:
    """Rows of one job log: step, time, loss, gradient norm, learning rate, seconds for each update and for data.

    A job starts at step 0 or at a checkpoint, which is a multiple of save_freq. LeRobot prints the first step
    rounded, so the start is the multiple of save_freq nearest to (first printed step - log_freq).
    """
    rows = []
    start = None
    for line in lines:
        match = LINE.match(line)
        if not match:
            continue
        if start is None:
            start = max(0, round((rounded_step(match["step"]) - log_freq) / save_freq) * save_freq)
        rows.append({
            "step": start + (len(rows) + 1) * log_freq, "time": float(match["time"]), "loss": float(match["loss"]),
            "grad_norm": float(match["grad"]), "lr": float(match["lr"]),
            "update_seconds": float(match["update"]), "data_seconds": float(match["data"]),
        })
    return rows


def merge_jobs(jobs: list[list[dict]]) -> list[dict]:
    """One curve from the logs of several jobs. A later job starts at a checkpoint and replaces the steps after it."""
    curve: list[dict] = []
    for rows in jobs:
        if not rows:
            continue
        first = rows[0]["step"]
        curve = [r for r in curve if r["step"] < first] + rows
    return curve


def mean(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def disk_bytes(path: Path) -> int:
    return int(subprocess.run(["du", "-sb", str(path)], check=True, capture_output=True, text=True).stdout.split()[0])


def gpu_peak(logs: Path, task: str) -> dict:
    """Largest memory in use on one GPU of the task, over all jobs. The task has its GPUs alone."""
    peak, load, counts = 0, [], set()
    for marker in sorted(logs.glob(f"{task}_*.gpu")):
        job = marker.stem.split("_", 1)[1]
        indices = {index.strip() for index in marker.read_text().split(",") if index.strip()}
        counts.add(len(indices))
        csv = logs / f"gpu_{job}.csv"
        if not csv.is_file():
            continue
        for row in csv.read_text().splitlines():
            parts = [p.strip() for p in row.split(",")]
            if len(parts) == 4 and parts[1] in indices and parts[2].isdigit():
                peak = max(peak, int(parts[2]))
                if parts[3].isdigit():
                    load.append(int(parts[3]))
    return {"gpu_count_of_the_task": sorted(counts), "memory_peak_mib_one_gpu": peak or None,
            "load_mean_percent": round(mean(load), 1) if load else None}


def plot(curve: list[dict], title: str, path: Path) -> None:
    sys.path.insert(0, str(REPO / "vla"))
    from vla_lab import iclr26_plot

    plt = iclr26_plot.pyplot()
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    steps = [r["step"] for r in curve]
    ax.plot(steps, [r["loss"] for r in curve], color=iclr26_plot.SERIES[0], linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("training loss (flow matching, log scale)")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default="full")
    parser.add_argument("--task", required=True)
    parser.add_argument("--home", type=Path, default=None)
    parser.add_argument("--log-freq", type=int, default=int(os.environ.get("LOG_FREQ", 10)))
    parser.add_argument("--save-freq", type=int, default=int(os.environ.get("SAVE_FREQ", 10000)))
    args = parser.parse_args()
    data = Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()
    home = args.home or Path(os.environ.get("COMPVLA_HOME", data / "compvla"))
    root = home / "train_results" / args.run
    logs = sorted((root / "logs").glob(f"{args.task}_*.log"), key=lambda p: p.stat().st_mtime)
    jobs = [parse_log(log.read_text(errors="replace").splitlines(), args.log_freq, args.save_freq) for log in logs]
    curve = merge_jobs(jobs)
    if not curve:
        print(f"[compvla_train_report] {args.task}: no training line in {len(logs)} log file(s) of run {args.run}")
        return 1
    train_seconds = sum(rows[-1]["time"] - rows[0]["time"] for rows in jobs if len(rows) > 1)
    logged_steps = sum(rows[-1]["step"] - rows[0]["step"] for rows in jobs if len(rows) > 1)
    checkpoints = sorted(p for p in (root / args.task / "checkpoints").glob("[0-9]*") if p.is_dir())
    out = {
        "run": args.run, "task": args.task, "jobs": [log.stem.split("_", 1)[1] for log in logs],
        "last_step": curve[-1]["step"], "log_lines": len(curve), "log_freq": args.log_freq,
        "loss_first_10_lines": mean(r["loss"] for r in curve[:10]), "loss_last_10_lines": mean(r["loss"] for r in curve[-10:]),
        "lowest_logged_loss": min(r["loss"] for r in curve),
        "learning_rate_last": curve[-1]["lr"],
        "seconds_per_step_wall": round(train_seconds / logged_steps, 4) if logged_steps else None,
        "update_seconds_mean": round(mean(r["update_seconds"] for r in curve), 4),
        "data_seconds_mean": round(mean(r["data_seconds"] for r in curve), 4),
        "train_hours_logged": round(train_seconds / 3600.0, 2),
        "gpu": gpu_peak(root / "logs", args.task),
        "checkpoints": [p.name for p in checkpoints],
    }
    if checkpoints:
        last = checkpoints[-1]
        out["checkpoint_model_gigabytes"] = round(disk_bytes(last / "pretrained_model") / 1e9, 2)
        if (last / "training_state").is_dir():
            out["checkpoint_training_state_gigabytes"] = round(disk_bytes(last / "training_state") / 1e9, 2)
        out["run_folder_gigabytes"] = round(disk_bytes(root / args.task) / 1e9, 2)
    target = HERE / "results" / f"train_{args.run}_{args.task}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1) + "\n")
    plot(curve, f"CompVLA, task {args.task}, run {args.run}: training loss", HERE / "figures" / f"train_{args.run}_{args.task}.png")
    print(f"[compvla_train_report] {args.task}: step {out['last_step']}, loss {out['loss_first_10_lines']:.4f} -> "
          f"{out['loss_last_10_lines']:.4f}, {out['seconds_per_step_wall']} s per step, wrote {target.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
