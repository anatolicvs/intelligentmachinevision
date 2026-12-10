# SPDX-License-Identifier: Apache-2.0
"""The figure of Task 9: how many seeds lift the box without the helper, and the training curves.

    python -m integrations.video_to_data.pipelines.plots --results integrations/video_to_data/results/residual_ppo_300it.json \
        integrations/video_to_data/results/residual_ppo_1200it.json --out integrations/video_to_data/figures/residual_ppo.png

Needs matplotlib (the pora environment has it).
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"object_curriculum": "#257de0", "chord_curriculum": "#f47230", "object_no_helper": "#00b894",
          "chord_no_helper": "#f2a600"}  # fixed slots 1 to 4
LABELS = {"object_curriculum": "object reward, helper curriculum", "chord_curriculum": "contact reward, helper curriculum",
          "object_no_helper": "object reward, no helper", "chord_no_helper": "contact reward, no helper"}


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", nargs="+", type=pathlib.Path, required=True, help="residual_ppo_*it.json, shortest first")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    data = [json.loads(p.read_text()) for p in args.results]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.3]})

    # (a) Seeds that lift the box in the nominal case, without the helper, for each training budget.
    variants = list(COLORS)
    width = 0.8 / len(data)
    x = np.arange(len(variants))
    for j, d in enumerate(data):
        frac = [d["summary"][v]["nominal"]["solved"] / d["summary"][v]["nominal"]["runs"] for v in variants]
        pos = x + (j - (len(data) - 1) / 2) * width
        bars = ax1.bar(pos, frac, width - 0.04, color=[COLORS[v] for v in variants], alpha=0.45 + 0.55 * j / max(len(data) - 1, 1),
                       zorder=2)
        for b, v in zip(bars, variants):
            s = d["summary"][v]["nominal"]
            ax1.annotate(f"{s['solved']}/{s['runs']}\n{d['iterations']} it", (b.get_x() + b.get_width() / 2, b.get_height()),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=INK)
    ax1.set_xticks(x, ["object\ncurriculum", "contact\ncurriculum", "object\nno helper", "contact\nno helper"])
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("share of seeds that lift the box, helper off")
    ax1.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax1.set_title("(a) Test without the helper, nominal box", loc="left", fontsize=10, color=INK)

    # (b) Training: mean completion of the 8 training episodes, mean over seeds, of the longest budget.
    d = data[-1]
    ends = {}
    for v in variants:
        runs = [r for r in d["runs"] if r["variant"] == v]
        it = np.array([h["iteration"] for h in runs[0]["history"]])
        comp = np.mean([[h["completion"] for h in r["history"]] for r in runs], axis=0)
        ax2.plot(it, comp, color=COLORS[v], lw=2)
        ends[v] = (it[-1], comp[-1])
    # End labels, pushed apart so that no two overlap (0.055 of the axis at least).
    order = sorted(ends, key=lambda v: ends[v][1])
    ys = [ends[v][1] for v in order]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + 0.055)
    for v, y in zip(order, ys):
        ax2.annotate(LABELS[v], ends[v], xytext=(ends[v][0] + 0.02 * d["iterations"], y), textcoords="data", color=INK,
                     fontsize=8, va="center", arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
    end = 0.8 * (d["iterations"] - 1)
    ax2.axvline(end, color=MUTED, lw=1, ls=":")
    ax2.annotate("curriculum: helper at 0 from here", (end, 0.05), xytext=(-4, 0), textcoords="offset points",
                 ha="right", fontsize=8, color=MUTED)
    ax2.set_xlim(0, d["iterations"] * 1.55)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("PPO iteration (8 episodes each)")
    ax2.set_ylabel("share of the clip before a failure")
    ax2.grid(color=GRID, lw=0.8)
    ax2.set_title(f"(b) Training, {len(runs)} seeds, helper on as scheduled", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(args.out)


if __name__ == "__main__":
    main()
