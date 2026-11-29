"""Lesson E, training path: read the log of a short openpi training run and write its facts as JSON.

Plain words. slurms/vla_libero_train_check.sh runs openpi `scripts/train.py` for a few hundred steps. openpi prints one
line each `log_interval` steps: "Step 100: loss=0.0412, grad_norm=..., param_norm=..." (scripts/train.py:262-267).
The Slurm script puts the time in front of each line. This tool reads those lines and answers four questions:
the loss at the start and at the end, the steps for each second, the peak GPU memory, and if a checkpoint is on disk.

This is a check of the training path. It is not a trained policy: 1,000 steps are 3 % of the 30,000 steps of the config.

Run from the repository root (the Slurm script does this at its end):
  pixi run --frozen python vla/tools/openpi_train_log.py --log train.log --gpu gpu.csv \
      --checkpoints /data/dust/group/it/crystalsfirst/aytac/openpi/train/checkpoints/pi0_libero_low_mem_finetune/maxwell_check \
      --out vla/figures/libero/train_check.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

STEP_LINE = re.compile(r"^(?P<time>\d+(?:\.\d+)?)\s.*?Step (?P<step>\d+): (?P<info>.+)$")


def parse_steps(lines) -> list[dict]:
    """One row for each "Step N: key=value, ..." line: time (seconds), step, and the values (loss, grad_norm, ...)."""
    rows = []
    for line in lines:
        match = STEP_LINE.match(line.rstrip("\n"))
        if not match:
            continue
        row = {"time": float(match["time"]), "step": int(match["step"])}
        for part in match["info"].split(", "):
            key, _, value = part.partition("=")
            try:
                row[key.strip()] = float(value)
            except ValueError:
                continue
        if "loss" in row:
            rows.append(row)
    return rows


def read_lines(path: Path) -> list[str]:
    """Lines of a log. openpi prints a carriage return in front of "Step N:" (it clears the progress bar): drop it.

    The file is read as bytes: Python's text mode would turn each carriage return into a line end.
    """
    return path.read_bytes().decode(errors="replace").replace("\r", "").split("\n")


def steps_per_second(rows: list[dict]) -> float | None:
    """Rate between the first logged step after step 0 and the last logged step. Step 0 holds the compile time."""
    later = [row for row in rows if row["step"] > 0]
    if len(later) < 2 or later[-1]["time"] <= later[0]["time"]:
        return None
    return (later[-1]["step"] - later[0]["step"]) / (later[-1]["time"] - later[0]["time"])


def gpu_peaks(lines) -> dict:
    """Peak of the two memory columns of the GPU log: 'seconds,MiB in use on the GPU,MiB of the training process'."""
    total = process = 0
    for line in lines:
        cells = line.strip().split(",")
        if len(cells) >= 3 and cells[1].strip().isdigit():
            total = max(total, int(cells[1]))
            process = max(process, int(cells[2]) if cells[2].strip().isdigit() else 0)
    return {"gpu_peak_total_mib": total, "gpu_peak_process_mib": process}


def checkpoint_rows(root: Path) -> list[dict]:
    """One row for each saved step below the experiment directory: step, items, bytes."""
    rows = []
    for directory in sorted((d for d in root.iterdir() if d.is_dir() and d.name.isdigit()), key=lambda d: int(d.name)) if root.is_dir() else []:
        files = [f for f in directory.rglob("*") if f.is_file()]
        rows.append({"step": int(directory.name), "items": sorted(d.name for d in directory.iterdir()),
                     "files": len(files), "bytes": sum(f.stat().st_size for f in files)})
    return rows


def summary(rows: list[dict], gpu: dict, checkpoints: list[dict], extra: dict | None = None) -> dict:
    """The facts of the run. `verdict` is "training path verified" only with a lower loss and a checkpoint with parameters."""
    out = dict(extra or {})
    out.update(gpu)
    out["logged_steps"] = len(rows)
    out["checkpoints"] = checkpoints
    if rows:
        rate = steps_per_second(rows)
        out.update({"first_step": rows[0]["step"], "first_loss": rows[0]["loss"], "last_step": rows[-1]["step"],
                    "last_loss": rows[-1]["loss"], "steps_per_second": round(rate, 3) if rate else None,
                    "loss_curve": [[row["step"], row["loss"]] for row in rows]})
    ok = bool(rows) and len(rows) >= 2 and rows[-1]["loss"] < rows[0]["loss"] and any("params" in c["items"] for c in checkpoints)
    out["verdict"] = "training path verified" if ok else "training path NOT verified"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", required=True, help="training log with a time in front of each line")
    ap.add_argument("--gpu", default="", help="GPU memory log (CSV)")
    ap.add_argument("--checkpoints", required=True, help="experiment directory: <checkpoint base>/<config>/<experiment>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", default="{}", help="JSON object with more facts (job, node, GPU, config, steps)")
    args = ap.parse_args()
    rows = parse_steps(read_lines(Path(args.log)))
    gpu = gpu_peaks(Path(args.gpu).read_text().splitlines()) if args.gpu and Path(args.gpu).exists() else {}
    result = summary(rows, gpu, checkpoint_rows(Path(args.checkpoints)), json.loads(args.extra))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "loss_curve"}, indent=1))
    return 0 if result["verdict"] == "training path verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
