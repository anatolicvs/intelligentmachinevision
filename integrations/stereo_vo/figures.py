# SPDX-License-Identifier: Apache-2.0
"""Tile figures of the Stereo_VO integration and of interactive_math/robotics/23_stereo_depth.py (own code).

The figures use shared/flow_figure.py (colored tiles, white icons, dashed groups). Regenerate from the repository root:

    python integrations/stereo_vo/figures.py          # writes integrations/stereo_vo/assets/*.svg and *.png
    python integrations/stereo_vo/figures.py --check  # fails if the SVG text inside notebook 23 is out of date

The PNG needs rsvg-convert (librsvg). Notebook 23 holds the pipeline SVG as a string constant (PIPELINE_SVG),
because a notebook in the browser reads no files; the test test_notebook_pipeline_svg_is_current compares the two.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "shared"))
import flow_figure as ff  # noqa: E402

ASSETS = HERE / "assets"
NOTEBOOK = ROOT / "interactive_math" / "robotics" / "23_stereo_depth.py"
_LINE = '<g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">'


def _icon_depth(bg: str) -> str:
    """Two camera centres, their rays meet at a point: depth from disparity."""
    del bg
    cams = '<path d="M12 84 H36 M64 84 H88" stroke-width="6"/>'
    rays = '<path d="M24 84 L50 20 M76 84 L50 20" stroke-width="4"/>'
    point = '<circle cx="50" cy="20" r="8" fill="#fff"/>'
    ruler = '<path d="M90 20 V84 M84 20 H96 M84 84 H96" stroke-width="3.5"/>'
    return f'{_LINE}{cams}{rays}{point}{ruler}</g>'


def _icon_corner(bg: str) -> str:
    """A corner seen in two frames, with the motion between them."""
    del bg
    old = '<path d="M14 70 L34 30 L54 70" stroke-width="4" stroke-dasharray="7 6"/>'
    new = '<path d="M46 62 L66 22 L86 62" stroke-width="6"/>'
    arrow = '<path d="M36 34 L60 26 M52 20 L62 26 L54 34" stroke-width="4"/>'
    return f'{_LINE}{old}{new}{arrow}</g>'


def _icon_factor_graph(bg: str) -> str:
    """Poses on a row, landmarks above, factors between them: a small bundle adjustment window."""
    poses = "".join(f'<circle cx="{x}" cy="76" r="9" fill="#fff"/>' for x in (14, 50, 86))
    marks = "".join(f'<rect x="{x - 8}" y="14" width="16" height="16" fill="{bg}"/>' for x in (32, 68))
    edges = ('<path d="M14 76 H86" stroke-width="5"/>'
             '<path d="M14 76 L32 22 L50 76 L68 22 L86 76" stroke-width="3"/>')
    return f'{_LINE}{edges}{poses}{marks}</g>'


ff.ICONS["depth"] = _icon_depth
ff.ICONS["corner"] = _icon_corner
ff.ICONS["factor_graph"] = _icon_factor_graph


def pipeline() -> ff.Figure:
    return ff.Figure(
        slug="stereo-vo-pipeline",
        title="One frame of twin_vo",
        desc=("A rectified stereo pair enters. KLT follows the corners of the last left image, the right image gives "
              "each corner a depth in metres, PnP with RANSAC gives the motion, and a sliding window of 10 frames "
              "refines it. The pose leaves as ROS 2 odometry; the tracks and the window go on to the next frame."),
        stages=(
            ff.Stage("pair", ("Stereo pair",), "input", "stereo", "rectified, gray"),
            ff.Stage("track", ("Track",), "step", "corner", "KLT, round trip"),
            ff.Stage("depth", ("Depth",), "step", "depth", "z = f b / d"),
            ff.Stage("motion", ("Motion",), "step", "dice", "PnP + RANSAC"),
            ff.Stage("window", ("Window",), "step", "factor_graph", "GTSAM, 10 frames"),
            ff.Stage("odom", ("Odometry",), "data", "file_out", "Odometry, TF"),
        ),
        group=("track", "window", "twin_vo_core: C++, no ROS"),
        feedback=("window", "track", "tracks and pose go to the next frame"),
        pitch=230,
    )


def study() -> ff.Figure:
    E, G = ff.Edge, ff.Group
    return ff.Figure(
        slug="stereo-vo-study",
        title="Three stereo trackers on the same flights",
        desc=("The drone flights and room loops of the cuVSLAM lesson give stereo frames and the exact MuJoCo path. "
              "A view in the KITTI layout feeds twin_vo, offline and as ROS 2 nodes. The own NumPy pipeline and cuVSLAM "
              "read the same frames. One scoring function gives ATE and RPE for every run."),
        stages=(
            ff.Stage("flights", ("Flights",), "input", "drone", "160 drone, 120 room", col=0, row=1),
            ff.Stage("view", ("KITTI view",), "step", "folder", "image_0, image_1", col=1, row=0),
            ff.Stage("twin", ("twin_vo",), "step", "corner", "kitti_runner, ROS 2", col=2, row=0),
            ff.Stage("numpy", ("NumPy VO",), "step", "exercise", "own code, tested", col=2, row=1),
            ff.Stage("cuvslam", ("cuVSLAM",), "step", "track", "earlier lesson", gpu=True, col=2, row=2),
            ff.Stage("score", ("Score",), "guard", "chart", "ATE, RPE, scale", col=3, row=1),
            ff.Stage("results", ("Results",), "data", "database", "results/*.json", col=4, row=1),
        ),
        edges=(E("flights", "view", bend="src"), E("view", "twin"), E("flights", "numpy"),
               E("flights", "cuvslam", bend="src"), E("twin", "score"), E("numpy", "score"), E("cuvslam", "score"),
               E("score", "results")),
        groups=(G(("twin", "numpy", "cuvslam"), "Trackers"),),
        gpu_legend="runs on a GPU",
        margin=150,
    )


def write(fig: ff.Figure, name: str, scale: float = 2.0) -> pathlib.Path:
    ASSETS.mkdir(parents=True, exist_ok=True)
    svg = ASSETS / f"{name}.svg"
    svg.write_text(ff.render(fig), encoding="utf-8")
    tool = shutil.which("rsvg-convert")
    if tool:
        subprocess.run([tool, "-z", str(scale), "-o", str(svg.with_suffix(".png")), str(svg)], check=True)
    return svg


def notebook_svg() -> str:
    """The pipeline SVG as notebook 23 embeds it: one line, no XML declaration."""
    text = ff.render(pipeline())
    text = re.sub(r"<\?xml[^>]*\?>\s*", "", text)
    # Scale with the notebook column: drop the fixed size of the root element, keep its viewBox.
    text = re.sub(r"^<svg([^>]*?) width=\"[0-9.]+\" height=\"[0-9.]+\"", r'<svg\1 style="width:100%;height:auto"', text)
    return " ".join(text.split())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only compare the SVG of notebook 23 with a fresh one")
    args = ap.parse_args()
    if args.check:
        text = NOTEBOOK.read_text(encoding="utf-8")
        ok = repr(notebook_svg()) in text
        print("notebook 23 pipeline SVG is", "current" if ok else "OUT OF DATE")
        raise SystemExit(0 if ok else 1)
    for name, fig in (("pipeline", pipeline()), ("study", study())):
        print(write(fig, name))


if __name__ == "__main__":
    main()
