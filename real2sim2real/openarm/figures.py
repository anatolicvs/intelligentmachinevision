"""Tile figure of the OpenArm lesson (style of shared/flow_figure.py).

    python real2sim2real/openarm/figures.py [SCENE]

writes real2sim2real/openarm/assets/openarm_chain.svg and .png (the PNG needs rsvg-convert).
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared"))

import flow_figure as ff  # noqa: E402
from flow_figure import Edge, Figure, Group, Stage  # noqa: E402

OUT = ROOT / "real2sim2real" / "openarm" / "assets" / "openarm_chain"

FIGURE = Figure(
    slug="r2s-openarm-chain",
    title="From your video to OpenArm in your room",
    desc=("Top row: the video becomes a physics scene. Bottom row, from right to left: the OpenArm model joins the "
          "scene, the reach map and a settle test check it, scripted picks run under the guard, and a table of "
          "success rates comes out."),
    stages=(
        Stage("video", ("Your video",), "input", "film", "MP4, slow walk", col=0, row=0),
        Stage("frames", ("Frames",), "step", "camera", "capture.images", col=1, row=0),
        Stage("poses", ("Poses",), "step", "track", "COLMAP", col=2, row=0),
        Stage("metric", ("Metres, up",), "step", "axes", "depth network", gpu=True, col=3, row=0),
        Stage("objects", ("Objects",), "step", "mask", "masks, hulls", gpu=True, col=4, row=0),
        Stage("scene", ("Scene",), "data", "file_out", "MJCF, settle", col=5, row=0),
        Stage("model", ("OpenArm",), "input", "arm", "MJCF + URDF", col=5, row=1),
        Stage("place", ("Place",), "step", "pin", "riser, shoulder", col=4, row=1),
        Stage("reach", ("Reach map",), "step", "map", "which points", col=3, row=1),
        Stage("pick", ("Pick",), "step", "gripper", "friction only", col=2, row=1),
        Stage("guard", ("Guard",), "guard", "shield", "every step", col=1, row=1),
        Stage("bench", ("Benchmark",), "data", "chart", "Wilson 95 %", col=0, row=1),
    ),
    edges=(
        Edge("video", "frames"), Edge("frames", "poses"), Edge("poses", "metric"), Edge("metric", "objects"),
        Edge("objects", "scene"), Edge("scene", "model"), Edge("model", "place"), Edge("place", "reach"),
        Edge("reach", "pick"), Edge("pick", "guard"), Edge("guard", "bench"),
    ),
    groups=(
        Group(("video", "frames", "poses", "metric", "objects", "scene"), "Real to sim: the existing chain",
              align="start"),
        Group(("model", "place", "reach", "pick", "guard"), "New: OpenArm stages"),
    ),
    margin=150,
)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ff._write(FIGURE, OUT, no_png=False, scale=2.0)
    if len(sys.argv) > 1:  # a scene folder with the robot stage: also the picture strip of one pick
        sys.path.insert(0, str(ROOT))
        from real2sim2real.core.bundle import SceneBundle
        pick_strip(SceneBundle(sys.argv[1]).stage_dir("robot"), OUT.parent / "openarm_pick.png")


def pick_strip(robot_dir: pathlib.Path, out: pathlib.Path) -> None:
    """Five pictures of one scripted pick, side by side, with the phase written under each."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from real2sim2real.plugins.robot_openarm import run_episode
    shots: list = []
    row = run_episode(robot_dir, 0, snapshots=shots, camera="target")
    h, w = shots[0][1].shape[:2]
    strip = Image.new("RGB", (w * len(shots), h + 40), "white")
    draw = ImageDraw.Draw(strip)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for i, (phase, img) in enumerate(shots):
        strip.paste(Image.fromarray(np.asarray(img)), (i * w, 0))
        draw.text((i * w + 12, h + 8), f"{i + 1}. {phase}", fill=(27, 27, 27), font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out)
    print(out, {k: row[k] for k in ("success", "lift_m")})


if __name__ == "__main__":
    main()
