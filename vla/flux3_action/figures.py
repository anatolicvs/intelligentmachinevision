"""Figures of the README from the JSON tables in vla/flux3_action/results.

    python -m vla.flux3_action.figures --results vla/flux3_action/results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"root": "#1f77b4", "gd": "#2ca02c", "sd": "#d62728", "fp8r": "#9467bd", "hold": "#7f7f7f"}


def droid_figure(droid: dict, out: Path) -> None:
    runs = {r["name"]: r for r in droid["runs"]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    for name in ("root", "gd", "sd", "fp8r"):
        if name in runs:
            y = np.asarray(runs[name]["arm_mae_by_step"])
            ax.plot(np.arange(1, len(y) + 1) / 15, y, label=name, color=COLORS[name])
    hold = next((r["hold_arm_mae_by_step"] for r in droid["runs"] if r.get("hold_arm_mae_by_step")), None)
    if hold:
        y = np.asarray(hold)
        ax.plot(np.arange(1, len(y) + 1) / 15, y, color=COLORS["hold"], ls="--", label="hold")
    ax.set(xlabel="time after the observation (s)", ylabel="arm joint error (rad)",
           title="Error over the 32-step chunk")
    ax.legend()

    ax = axes[1]
    steps = [(s, f"root_steps{s}" if s != 4 else "root") for s in (1, 2, 4, 8)]
    pts = [(s, runs[n]) for s, n in steps if n in runs]
    if pts:
        ax.errorbar([s for s, _ in pts], [r["arm_mae"] for _, r in pts],
                    yerr=np.array([[r["arm_mae"] - r["arm_mae_ci95"][0], r["arm_mae_ci95"][1] - r["arm_mae"]]
                                   for _, r in pts]).T, marker="o", capsize=3, label="root")
        ax2 = ax.twinx()
        ax2.plot([s for s, _ in pts], [r["latency_s"]["p50"] for _, r in pts], "s--", color="#ff7f0e")
        ax2.set_ylabel("chunk latency p50 (s)", color="#ff7f0e")
    for name in ("gd", "sd"):
        if name in runs:
            ax.scatter([runs[name]["sampler"]["steps"]], [runs[name]["arm_mae"]], color=COLORS[name], label=name,
                       zorder=3)
    ax.set(xscale="log", xticks=[1, 2, 4, 8], xticklabels=["1", "2", "4", "8"], xlabel="sampler steps",
           ylabel="arm joint error (rad)", title="Steps: error and latency")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc="upper center")

    ax = axes[2]
    names = [n for n in ("root_g1a1", "root_g2a1", "root", "root_g6a1", "root_g4a4") if n in runs]
    labels = [f"{runs[n]['sampler']['guidance']:g} / {runs[n]['sampler']['guidance_action']:g}" for n in names]
    vals = [runs[n]["arm_mae"] for n in names]
    err = np.array([[runs[n]["arm_mae"] - runs[n]["arm_mae_ci95"][0], runs[n]["arm_mae_ci95"][1] - runs[n]["arm_mae"]]
                    for n in names]).T if names else None
    ax.bar(range(len(names)), vals, yerr=err, capsize=3, color="#1f77b4")
    ax.set(xticks=range(len(names)), xticklabels=labels, xlabel="guidance video / action",
           ylabel="arm joint error (rad)", title="Guidance")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def loop_figure(sim: dict, out: Path) -> None:
    order = [("zero_shot", "zero shot"), ("round1", "round 1"), ("round2_random", "round 2, random seeds"),
             ("round2", "round 2, failure seeds")]
    present = [(k, lab) for k, lab in order if k in sim]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.38
    for j, task in enumerate(("red", "green")):
        x = np.arange(len(present)) + (j - 0.5) * width
        e = [sim[k][k][task] if task in sim[k].get(k, {}) else None for k, _ in present]
        rates = [v["rate"] if v else np.nan for v in e]
        lo = [v["rate"] - v["wilson95"][0] if v else 0 for v in e]
        hi = [v["wilson95"][1] - v["rate"] if v else 0 for v in e]
        color = "#d62728" if task == "red" else "#2ca02c"
        ax.bar(x, rates, width, yerr=[lo, hi], capsize=3, label=f"{task} cube",
               color=color, alpha=0.8, error_kw={"ecolor": color, "lw": 1.5})
        for xi, v in zip(x, e):
            if v is not None:
                top = v["wilson95"][1]
                ax.text(xi, min(top + 0.025, 0.96), f"{v['success']}/{v['n']}", ha="center", va="bottom",
                        fontsize=8.5, color=color)
    ax.set(xticks=range(len(present)), xticklabels=[lab for _, lab in present], ylim=(0, 1.05),
           ylabel="success rate (95 % Wilson)", title="Closed loop in MuJoCo: test seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args(argv)
    r = args.results
    if (r / "droid.json").exists():
        droid_figure(json.loads((r / "droid.json").read_text()), r / "droid.png")
    if (r / "sim.json").exists():
        loop_figure(json.loads((r / "sim.json").read_text()), r / "loop.png")
    print(f"[figures] {r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
