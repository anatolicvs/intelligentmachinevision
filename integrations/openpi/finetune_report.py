#!/usr/bin/env python3
"""Facts of the fine-tuning runs of pi0, pi0-FAST and pi0.5 on LIBERO (ours): loss, speed, success in the simulator.

slurms/openpi_finetune.sh writes one folder for each model and experiment: train.log (the lines of the upstream trainer
with a time in front), gpu_util_JOB.csv, and eval_ours/ and eval_official/ with one JSON line for each trial.
This file turns them into integrations/openpi/results/finetune_CONFIG.json and the comparison figure. From the repository root:

    pixi run --frozen -e pora python integrations/openpi/finetune_report.py --config pi0_libero
    pixi run --frozen -e pora python integrations/openpi/finetune_report.py --figure
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "vla" / "tools"))
from openpi_train_log import parse_steps, read_lines  # noqa: E402

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
MODELS = {"pi0_libero": "pi0", "pi0_fast_libero": "pi0-FAST", "pi05_libero": "pi0.5"}


def wilson(successes: int, trials: int, z: float = 1.959964) -> list[float]:
    """95 % Wilson interval of a success rate, in percent."""
    if trials == 0:
        return [0.0, 100.0]
    p, d = successes / trials, 1 + z * z / trials
    center, half = p + z * z / (2 * trials), z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2))
    return [round(100 * (center - half) / d, 2), round(100 * (center + half) / d, 2)]


def success(folder: pathlib.Path) -> dict:
    """Success of one checkpoint: each suite and all trials. A repeated trial counts one time (the last line)."""
    rows = {}
    for path in sorted(folder.glob("episodes_*.jsonl"), key=lambda p: p.stat().st_mtime):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            rows[(row["suite"], row["task_id"], row["trial"])] = row
    out = {}
    for suite in [*SUITES, "all"]:
        part = [r for key, r in rows.items() if suite in (key[0], "all")]
        if part:
            wins = sum(bool(r["success"]) for r in part)
            out[suite] = {"successes": wins, "trials": len(part), "rate": round(100 * wins / len(part), 2),
                          "wilson_95": wilson(wins, len(part))}
    if rows:
        out["errors"] = sum(r.get("error") is not None for r in rows.values())
        out["infer_ms_median"] = round(float(np.median([r["infer_ms_mean"] for r in rows.values()])), 1)
    return out


def paired(ours: pathlib.Path, official: pathlib.Path) -> dict:
    """Trials with the same task and start state: who wins the trials in which the two checkpoints differ (exact sign test)."""
    table = []
    for folder in (ours, official):
        rows = {}
        for path in folder.glob("episodes_*.jsonl"):
            for line in path.read_text().splitlines():
                r = json.loads(line)
                rows[(r["suite"], r["task_id"], r["trial"])] = bool(r["success"])
        table.append(rows)
    common = table[0].keys() & table[1].keys()
    only_ours = sum(table[0][k] and not table[1][k] for k in common)
    only_official = sum(table[1][k] and not table[0][k] for k in common)
    n, k = only_ours + only_official, min(only_ours, only_official)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"trials": len(common), "only_ours": only_ours, "only_official": only_official, "sign_test_p": round(p, 4)}


def training(folder: pathlib.Path) -> dict:
    if not (folder / "train.log").exists():      # a run that only evaluates a published checkpoint
        return {}
    rows = parse_steps(read_lines(folder / "train.log"))      # openpi puts a carriage return before each "Step N:"
    if not rows:
        return {}
    last_start = max(i for i, r in enumerate(rows) if r["step"] == rows[0]["step"])      # a repeated run: keep the last one
    rows = rows[last_start:]
    speeds = [(b["step"] - a["step"]) / (b["time"] - a["time"]) for a, b in zip(rows[1:], rows[2:]) if b["time"] > a["time"]]
    tail = [r["loss"] for r in rows[-20:]]
    keep = sorted({0, len(rows) - 1, *np.unique(np.geomspace(1, len(rows), 60).astype(int) - 1).tolist()})
    return {"steps": rows[-1]["step"], "loss_first": rows[0]["loss"], "loss_last_1000_steps": round(float(np.mean(tail)), 5),
            "steps_per_second": round(float(np.median(speeds)), 3) if speeds else None,
            "hours": round((rows[-1]["time"] - rows[0]["time"]) / 3600, 2),
            "curve": [[rows[i]["step"], rows[i]["loss"], rows[i].get("grad_norm")] for i in keep]}


def gpu(folder: pathlib.Path) -> dict:
    memory, load = [], []
    for path in folder.glob("gpu_util_*.csv"):
        for line in path.read_text().splitlines()[1:]:
            cells = [c.strip() for c in line.split(",")]
            if len(cells) == 4 and re.match(r"\d+ %", cells[2]):
                load.append(int(cells[2].split()[0]))
                memory.append(int(cells[3].split()[0]))
    return {"memory_peak_mib": max(memory), "load_median_percent": float(np.median(load))} if memory else {}


def to_tensorboard(folder: pathlib.Path, name: str) -> None:
    root = os.environ.get("TENSORBOARD_ROOT")
    if not root or not (folder / "train.log").exists():
        return
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("[report] tensorboard is not installed here: run it with 'pixi run --frozen -e default python' for the event files")
        return
    with SummaryWriter(str(pathlib.Path(root) / "openpi_finetune" / name)) as writer:
        rows = parse_steps(read_lines(folder / "train.log"))
        starts = [i for i, row in enumerate(rows) if row["step"] == 0]
        for row in rows[starts[-1] if starts else 0:]:      # a repeated training appends to the log: take the last one
            for key, value in row.items():
                if key not in ("time", "step"):
                    writer.add_scalar(f"train/{key}", value, row["step"], walltime=row.get("time"))


def figure(out: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {c: json.loads((HERE / "results" / f"finetune_{c}.json").read_text()) for c in MODELS
            if (HERE / "results" / f"finetune_{c}.json").exists()}
    colors = {"pi0_libero": "#246bce", "pi0_fast_libero": "#b45b1b", "pi05_libero": "#147a68"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    for config, d in data.items():
        curve = np.array([[s, l] for s, l, _ in d["training"]["curve"]])
        left.plot(curve[:, 0] + 1, curve[:, 1], color=colors[config], label=MODELS[config])
    left.set(xscale="log", yscale="log", xlabel="training step", ylabel="training loss", title="Loss (each model has its own loss)")
    left.legend(frameon=False)
    width, places = 0.13, np.arange(len(SUITES) + 1)
    for i, (config, d) in enumerate(data.items()):
        for j, who in enumerate(("ours", "official")):
            s = d["success"].get(who)
            if not s:
                continue
            rate = [s[k]["rate"] if k in s else np.nan for k in [*SUITES, "all"]]
            low = [s[k]["wilson_95"][0] if k in s else np.nan for k in [*SUITES, "all"]]
            high = [s[k]["wilson_95"][1] if k in s else np.nan for k in [*SUITES, "all"]]
            x = places + (2 * i + j - 2.5) * width
            right.bar(x, rate, width * 0.92, color=colors[config], alpha=1.0 if who == "ours" else 0.4,
                      label=f"{MODELS[config]}, {'our fine-tune' if who == 'ours' else 'published checkpoint'}")
            right.errorbar(x, rate, [np.subtract(rate, low), np.subtract(high, rate)], fmt="none", ecolor="#333333", lw=1)
    right.set_xticks(places, ["spatial", "object", "goal", "long (10)", "all"])
    right.set(ylabel="success in LIBERO (%)", ylim=(0, 105), title="Success with 95 % Wilson interval")
    right.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.36))
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"[report] {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default = pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "openpi" / "finetune"
    ap.add_argument("--root", type=pathlib.Path, default=default)
    ap.add_argument("--config", choices=list(MODELS))
    ap.add_argument("--exp", default="full")
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--normalization", nargs=2, metavar=("QUANTILE_RUN", "ZSCORE_RUN"),
                    help="two runs of the stage official with --config: write results/fast_normalization.json")
    args = ap.parse_args()
    if args.normalization:
        out = {"config": args.config, "checkpoint": f"gs://openpi-assets/checkpoints/{args.config}"}
        for label, run in zip(("quantile", "zscore"), args.normalization):
            out[label] = success(args.root / args.config / run / "eval_official")
        target = HERE / "results" / "fast_normalization.json"
        target.write_text(json.dumps(out, indent=1) + "\n")
        print(f"[report] {target}")
    elif args.config:
        folder = args.root / args.config / args.exp
        facts = {"config": args.config, "model": MODELS[args.config], "experiment": args.exp, "training": training(folder),
                 "gpu": gpu(folder), "success": {}}
        for who in ("ours", "official"):
            if (folder / f"eval_{who}").is_dir():
                facts["success"][who] = success(folder / f"eval_{who}")
        if len(facts["success"]) == 2:
            facts["paired"] = paired(folder / "eval_ours", folder / "eval_official")
        to_tensorboard(folder, f"{args.config}_{args.exp}")
        target = (HERE / "results" / f"finetune_{args.config}.json") if args.exp == "full" else folder / "facts.json"
        target.write_text(json.dumps(facts, indent=1) + "\n")
        print(f"[report] {target}")
    if args.figure:
        figure(HERE / "figures" / "06_three_models.png")


if __name__ == "__main__":
    main()
