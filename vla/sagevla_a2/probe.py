"""Batch-size probe of the fine-tune: GPU memory and throughput of a few steps for each batch size (ours).

    python -m vla.sagevla_a2.probe --summarize DIR --batch 16 --gpus 4 --status 0
    python -m vla.sagevla_a2.probe --kind DIR                    # ok, oom or error
    python -m vla.sagevla_a2.probe --over-cap DIR --cap 0.8      # exit 0 if the run of DIR used more than the cap
    python -m vla.sagevla_a2.probe --pick ROOT --cap 0.8

slurms/sagevla_a2.sh (stage `probe`) runs lerobot_train.py for `TRAIN["probe_steps"]` steps with each batch size
of `TRAIN["batch_probe"]` (per GPU). Each run writes DIR = ROOT/b<batch>/ with train.log (one log line for each
step) and gpu.csv (nvidia-smi each second: timestamp, index, utilization %, memory used MiB, memory total MiB).
`--summarize` turns them into DIR/probe.json. `--pick` takes the batch size with the highest throughput of the
runs that ended without error and used at most `cap` of the GPU memory, writes ROOT/probe.json and prints it.
It exits with 1 if no run ended without error: the fine-tune would fail in the same way. The stage stops the job
when a run fails for a reason other than out of memory (`--kind` gives `error`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
SKIP_STEPS = 3   # the first steps include compilation and the Triton autotuning


def step_times(text: str) -> list[dict]:
    """Step, update time and data time of each log line of lerobot_train.py."""
    rows = []
    for line in text.splitlines():
        line = ANSI.sub("", line)
        m = re.search(r"\bstep:([0-9.]+)\b", line)
        u = re.search(r"\bupdt_s:([0-9.]+)", line)
        d = re.search(r"\bdata_s:([0-9.]+)", line)
        if m and u:
            rows.append({"step": int(float(m.group(1))), "updt_s": float(u.group(1)),
                         "data_s": float(d.group(1)) if d else 0.0})
    return rows


def gpu_peak(text: str) -> dict:
    """Peak memory used (MiB), memory total (MiB) and mean utilization (%) of each GPU index."""
    out: dict[str, dict] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx, util, used, total = parts[1], float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            continue
        g = out.setdefault(idx, {"peak_mib": 0.0, "total_mib": total, "util": []})
        g["peak_mib"] = max(g["peak_mib"], used)
        g["util"].append(util)
    return {k: {"peak_mib": v["peak_mib"], "total_mib": v["total_mib"],
                "mean_util_pct": round(statistics.fmean(v["util"]), 1)} for k, v in out.items()}


def summarize(folder: pathlib.Path, batch: int, gpus: int, status: int) -> dict:
    log = folder / "train.log"
    rows = step_times(log.read_text(errors="replace")) if log.is_file() else []
    csv = folder / "gpu.csv"
    peak = gpu_peak(csv.read_text()) if csv.is_file() else {}
    timed = [r for r in rows if r["step"] > SKIP_STEPS]
    step_s = statistics.median(r["updt_s"] + r["data_s"] for r in timed) if timed else None
    text = log.read_text(errors="replace") if log.is_file() else ""
    oom = "OutOfMemoryError" in text or "CUDA out of memory" in text
    worst = max(peak.values(), key=lambda g: g["peak_mib"] / g["total_mib"]) if peak else None
    out = {"batch_per_gpu": batch, "gpus": gpus, "global_batch": batch * gpus, "status": status, "oom": oom,
           "steps_logged": len(rows), "steps_timed": len(timed),
           "step_s_median": round(step_s, 3) if step_s else None,
           "data_s_median": round(statistics.median(r["data_s"] for r in timed), 4) if timed else None,
           "samples_per_s": round(batch * gpus / step_s, 2) if step_s else None,
           "peak_gib": round(worst["peak_mib"] / 1024, 1) if worst else None,
           "total_gib": round(worst["total_mib"] / 1024, 1) if worst else None,
           "peak_fraction": round(worst["peak_mib"] / worst["total_mib"], 3) if worst else None,
           "gpu": peak}
    out["ok"] = status == 0 and not oom and step_s is not None
    out["kind"] = "ok" if out["ok"] else ("oom" if oom else "error")
    (folder / "probe.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def pick(results: list[dict], cap: float) -> dict | None:
    """The batch size with the highest throughput of the runs that ended well and stayed under the memory cap.
    If each good run is over the cap: the smallest good batch size. If no run ended well: None (the training
    would fail in the same way)."""
    good = [r for r in results if r["ok"]]
    if not good:
        return None
    fit = [r for r in good if r["peak_fraction"] is not None and r["peak_fraction"] <= cap]
    if not fit:
        small = min(good, key=lambda r: r["batch_per_gpu"])
        return {"batch_per_gpu": small["batch_per_gpu"], "reason": f"each run used more than {cap:.0%}: the smallest"}
    best = max(fit, key=lambda r: (r["samples_per_s"], r["batch_per_gpu"]))
    return {"batch_per_gpu": best["batch_per_gpu"],
            "reason": f"highest samples/s of the runs at or under {cap:.0%} of the GPU memory"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summarize", type=pathlib.Path)
    parser.add_argument("--over-cap", type=pathlib.Path)
    parser.add_argument("--kind", type=pathlib.Path)
    parser.add_argument("--pick", type=pathlib.Path)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--status", type=int, default=0)
    parser.add_argument("--cap", type=float, default=0.8)
    args = parser.parse_args()
    if args.summarize:
        r = summarize(args.summarize, args.batch, args.gpus, args.status)
        print(f"[probe] batch {r['batch_per_gpu']} per GPU: status {r['status']}, oom {r['oom']}, "
              f"{r['step_s_median']} s per step, {r['samples_per_s']} samples/s, "
              f"peak {r['peak_gib']} of {r['total_gib']} GiB ({r['peak_fraction']})", flush=True)
        return 0
    if args.kind:
        print(json.loads((args.kind / "probe.json").read_text())["kind"])
        return 0
    if args.over_cap:
        r = json.loads((args.over_cap / "probe.json").read_text())
        return 0 if (r["peak_fraction"] or 0) > args.cap else 1
    if args.pick:
        results = sorted((json.loads(p.read_text()) for p in args.pick.glob("b*/probe.json")),
                         key=lambda r: r["batch_per_gpu"])
        choice = pick(results, args.cap)
        if choice is None:
            print("[probe] no probe run ended well: see the train.log of each run", file=sys.stderr)
            return 1
        (args.pick / "probe.json").write_text(json.dumps({"cap": args.cap, "choice": choice, "runs": results},
                                                         indent=1) + "\n")
        print(choice["batch_per_gpu"])
        return 0
    parser.error("give --summarize, --kind, --over-cap or --pick")
    return 2


if __name__ == "__main__":
    sys.exit(main())
