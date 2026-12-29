"""Chart of the engine benchmark: control steps per second over the number of worlds (ours, Apache-2.0).

    python -m real2sim2real.benchmarks.nabla.chart
"""
from __future__ import annotations

import json
from pathlib import Path

from .run import DEST

OUT = Path(__file__).with_name("assets") / "speed.png"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LINES = (("mujoco", "MuJoCo C (all CPU cores)", "#257de0", "-"), ("mujoco_warp", "MuJoCo Warp (one GPU)", "#f47230", "-"),
         ("nabla", "NablaEngine (one GPU)", "#00b894", "-"), ("nabla_with_gradient", "NablaEngine with gradient", "#00b894", (0, (4, 2))))
TITLES = {"kitchen": "kitchen: 1 object", "tabletop": "tabletop: 4 objects", "g1_counter": "counter: G1 robot and objects"}


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = json.loads(DEST.read_text())["table"]
    scenes = list(dict.fromkeys(r["scene"] for r in rows))
    fig, axes = plt.subplots(1, len(scenes), figsize=(4.3 * len(scenes), 4.3), sharey=True, dpi=160)
    for ax, scene in zip(axes, scenes):
        part = [r for r in rows if r["scene"] == scene]
        for key, label, color, style in LINES:
            xy = [(r["worlds"], r[key + "_steps_per_s"]) for r in part if r[key + "_steps_per_s"]]
            ax.plot(*zip(*xy), color=color, linestyle=style, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1, label=label)
        ax.set(xscale="log", yscale="log")
        ax.set_xticks([r["worlds"] for r in part], [f"{r['worlds']:,}" for r in part])
        ax.minorticks_off()
        ax.set_title(TITLES.get(scene, scene), color=INK, fontsize=11, loc="left")
        ax.set_xlabel("simulated worlds at the same time", color=SOFT)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SOFT, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    axes[0].set_ylabel("control steps of 20 ms per second", color=SOFT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, labelcolor=SOFT, handlelength=3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT)
    print("wrote", OUT.name)


if __name__ == "__main__":
    main()
