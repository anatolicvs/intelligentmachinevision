"""Tile figure of the Mip-NeRF 360 remove-and-hold scenario in docs/robots.md, drawn with shared/flow_figure.py.

    python real2sim2real/experiments/mipnerf360_figures.py      # from the repository root

It writes real2sim2real/assets/mipnerf360_hold.svg and .png (the PNG needs rsvg-convert). It measures nothing.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared"))

import flow_figure as ff  # noqa: E402
from flow_figure import Edge, Figure, Group, Stage  # noqa: E402

OUT = ROOT / "real2sim2real" / "assets" / "mipnerf360_hold"

FIGURE = Figure(
    slug="r2s-mip360-hold",
    title="Remove and hold in a Mip-NeRF 360 scene",
    desc=("The counter photos of Mip-NeRF 360 become a physics scene. Then TidyBot or the G1 takes the candle off "
          "the counter and holds it. The hold check decides success at every control tick."),
    stages=(
        Stage("photos", ("Photos",), "input", "camera", "counter, 240 views", col=0, row=0),
        Stage("colmap", ("COLMAP model",), "step", "track", "shipped poses", col=1, row=0),
        Stage("metric", ("Metric",), "step", "axes", "DA3 scale, gravity", gpu=True, col=2, row=0),
        Stage("splat", ("Splat depth",), "step", "splat", "one geometry", gpu=True, col=3, row=0),
        Stage("hulls", ("Hulls",), "step", "cube_check", "masks, carving", gpu=True, col=4, row=0),
        Stage("scene", ("Scene",), "data", "file_out", "MJCF, 5 s settle", col=5, row=0),
        Stage("tb_grasp", ("Grasp",), "step", "arm", "TidyBot pads", col=5, row=1),
        Stage("tb_lift", ("Lift",), "step", "weight", "0.15 m up", col=4, row=1),
        Stage("tb_pull", ("Pull back",), "step", "arm", "over the edge", col=3, row=1),
        Stage("tb_back", ("Back off",), "step", "base", "base 0.30 m", col=2, row=1),
        Stage("tb_hold", ("Hold",), "step", "balance", "3 s still", col=1, row=1),
        Stage("g1_walk", ("Walk",), "step", "legs", "G1 to the counter", col=5, row=2),
        Stage("g1_grasp", ("Grasp",), "step", "humanoid", "thumb, fingers", col=4, row=2),
        Stage("g1_lift", ("Lift",), "step", "weight", "0.14 m up", col=3, row=2),
        Stage("g1_back", ("Step back",), "step", "legs", "0.35 m", col=2, row=2),
        Stage("g1_hold", ("Hold",), "step", "balance", "3 s standing", col=1, row=2),
        Stage("check", ("Hold check",), "guard", "shield", "4 tests each tick", col=0, row=1),
        Stage("result", ("Success rate",), "data", "chart", "Wilson 95 %", col=0, row=2),
    ),
    edges=(
        Edge("photos", "colmap"), Edge("colmap", "metric"), Edge("metric", "splat"), Edge("splat", "hulls"),
        Edge("hulls", "scene"), Edge("scene", "tb_grasp"), Edge("tb_grasp", "tb_lift"), Edge("tb_lift", "tb_pull"),
        Edge("tb_pull", "tb_back"), Edge("tb_back", "tb_hold"), Edge("tb_hold", "check"),
        Edge("scene", "g1_walk", side="right"), Edge("g1_walk", "g1_grasp"), Edge("g1_grasp", "g1_lift"),
        Edge("g1_lift", "g1_back"), Edge("g1_back", "g1_hold"), Edge("g1_hold", "check", bend="src"),
        Edge("check", "result", side="left"),
    ),
    groups=(
        Group(("photos", "colmap", "metric", "splat", "hulls", "scene"), "Real to sim: photos to a physics scene",
              align="start"),
        Group(("tb_grasp", "tb_lift", "tb_pull", "tb_back", "tb_hold"), "TidyBot: friction only"),
        Group(("g1_walk", "g1_grasp", "g1_lift", "g1_back", "g1_hold"), "Unitree G1: friction only"),
    ),
    margin=150,
)


def main() -> None:
    ff._write(FIGURE, OUT, no_png=False, scale=2.0)


if __name__ == "__main__":
    main()
