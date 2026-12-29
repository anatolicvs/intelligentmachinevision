"""Tile figure of the splat viewer and the Isaac Sim export (shared/flow_figure.py style).

    python real2sim2real/tools/figures_isaac.py     # writes real2sim2real/assets/isaac_usd.{svg,png}

The PNG needs `rsvg-convert` (librsvg).
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared"))
import flow_figure as ff  # noqa: E402

OUT = ROOT / "real2sim2real" / "assets"

ISAAC_USD = ff.Figure(
    slug="r2s-isaac-usd",
    title="View a splat, and export the scene to Isaac Sim",
    desc=("The splat of the recon stage feeds two paths. The viewer renders it at the browser camera with viser and "
          "gsplat. The plugin export.isaac_usd writes scene.usda with the splat in two USD formats and the rigid bodies "
          "of the curated assets; CPU tests check values, frames and units. Isaac Sim 6.2 loads the stage, renders the "
          "held-out cameras and lets the bodies settle; the numbers go to a results file."),
    stages=(
        ff.Stage("splat", ("Splat",), "input", "splat", "splat.ply, ckpt_last.pt", col=0, row=0),
        ff.Stage("viewer", ("Viewer",), "step", "camera", "viser, gsplat", gpu=True, col=1, row=0),
        ff.Stage("browser", ("Browser",), "data", "network", "ssh -L, port 8080", col=2, row=0),
        ff.Stage("bodies", ("Bodies",), "input", "cube_check", "assets, physics, curate", col=0, row=1),
        ff.Stage("export", ("export.isaac_usd",), "step", "file_out", "core env", col=1, row=1),
        ff.Stage("scene", ("scene.usda",), "data", "folder", "metres, +Z up", col=2, row=1,
                 sub2="simulation_isaac_usd"),
        ff.Stage("isaac", ("Isaac Sim 6.2",), "step", "gear", "RTX render, PhysX", gpu=True, col=3, row=1),
        ff.Stage("report", ("Report",), "data", "chart", "PSNR, settle", col=4, row=1),
        ff.Stage("tests", ("CPU tests",), "guard", "shield", "values, frames, units", col=2, row=2),
    ),
    edges=(
        ff.Edge("splat", "viewer"), ff.Edge("viewer", "browser"),
        ff.Edge("splat", "export", bend="src"), ff.Edge("bodies", "export"),
        ff.Edge("export", "scene"), ff.Edge("scene", "isaac"), ff.Edge("isaac", "report"),
        ff.Edge("export", "tests", bend="src"),
    ),
    groups=(
        ff.Group(("viewer", "browser"), "View"),
        ff.Group(("export", "scene", "tests"), "Export"),
        ff.Group(("isaac", "report"), "Isaac Sim check"),
    ),
    margin=150,
)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    svg = OUT / "isaac_usd.svg"
    svg.write_text(ff.render(ISAAC_USD), encoding="utf-8")
    tool = shutil.which("rsvg-convert")
    if tool is None:
        raise SystemExit("rsvg-convert not found: install librsvg")
    subprocess.run([tool, "-z", "2", "-o", str(svg.with_suffix(".png")), str(svg)], check=True)
    print(svg, svg.with_suffix(".png"))


if __name__ == "__main__":
    main()
