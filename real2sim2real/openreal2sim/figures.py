"""Figures of the OpenReal2Sim lesson.

    MUJOCO_GL=egl python -m real2sim2real.openreal2sim.figures

writes real2sim2real/openreal2sim/assets/tricks_chain.svg and .png (the PNG needs rsvg-convert) and twins.png.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "assets"


def chain() -> None:
    sys.path.insert(0, str(ROOT / "shared"))
    import flow_figure as ff
    from flow_figure import Edge, Figure, Group, Stage
    fig = Figure(
        slug="r2s-openreal2sim-tricks",
        title="Where each trick acts",
        desc=("Top row: a photo or video becomes objects with a pose. Bottom row, from right to left: the plugin "
              "assets.rest repairs the poses, the scene settles, and the motion of the video becomes robot goals."),
        stages=(
            Stage("video", ("Video",), "input", "film", "photo or MP4", col=0, row=0),
            Stage("mask", ("Masks",), "step", "mask", "fill score", gpu=True, col=1, row=0),
            Stage("slab", ("Table slab",), "step", "layers", "closed body", col=2, row=0),
            Stage("mesh", ("Meshes",), "step", "box", "one per object", gpu=True, col=3, row=0),
            Stage("scale", ("Camera scale",), "step", "dial", "depth, focal", col=4, row=0),
            Stage("twin", ("Which way round",), "step", "refresh", "render, compare", col=4, row=1),
            Stage("rest", ("Rest",), "step", "balance", "flat, in contact", col=3, row=1),
            Stage("settle", ("Settle test",), "guard", "shield", "5 s of physics", col=2, row=1),
            Stage("traj", ("Trajectory",), "step", "track", "camera removed", col=1, row=1),
            Stage("goal", ("Hand goals",), "data", "gripper", "new start, end", col=0, row=1),
        ),
        edges=(Edge("video", "mask"), Edge("mask", "slab"), Edge("slab", "mesh"), Edge("mesh", "scale"),
               Edge("scale", "twin"), Edge("twin", "rest"), Edge("rest", "settle"), Edge("settle", "traj"),
               Edge("traj", "goal")),
        groups=(Group(("twin", "rest"), "New in this testbed: assets.rest"),),
        margin=150,
    )
    ff._write(fig, OUT / "tricks_chain", no_png=False, scale=2.0)


def twins() -> None:
    """Photo, start pose and repaired pose of the three test objects, with the cost under each render."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image, ImageDraw, ImageFont

    from ..core import placement as P
    from . import experiments as E
    font = ImageFont.load_default(size=22)
    cell, rows = (360, 270), []
    for name in E.OBJECTS:
        V0, F, C = E.object_mesh(name)
        truth = P.move(P.about(P.turn(E.UP, 35), np.zeros(3)), V0)
        views = E.photos(name, 35, 1)
        flip = dict(P.twin_rotations(truth, E.UP))["yaw180"]
        S = P.move(P.shift([0.004, -0.004, 0.003]) @ P.about(P.turn([1, 1, 0], 6) @ flip, P.box_centre(truth)), truth)
        sc = P.Scorer(S, F, C, views)
        T, cost = P.refine(sc, P.choose_twin(sc, E.UP)[1])
        v = views[2]
        ys, xs = np.nonzero(v.mask)
        side = int(max(np.ptp(xs), np.ptp(ys) * 4 / 3) * 1.4)
        x0, y0 = int(xs.mean() - side / 2), int(ys.mean() - side * 3 / 8)
        tiles = []
        for M in (None, np.eye(4), T):
            img = v.rgb.copy()
            if M is not None:
                c, d = P.rasterize(P.move(v.T_cw @ M, S), F, C, v.K, E.W, E.H)
                img = np.where((d > 0)[..., None], c, 0.35 * img + 0.65 * 255)
            im = Image.fromarray(np.uint8(np.clip(img, 0, 255)))
            tiles.append(im.crop((x0, y0, x0 + side, y0 + side * 3 // 4)).resize(cell, Image.LANCZOS))
        rows.append((tiles, ("photo", f"start, cost {sc():.2f}", f"repaired, cost {cost:.2f}")))
    h = cell[1] + 40
    sheet = Image.new("RGB", (3 * cell[0] + 20, len(rows) * h), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (tiles, words) in enumerate(rows):
        for c, (im, w) in enumerate(zip(tiles, words)):
            sheet.paste(im, (c * (cell[0] + 10), r * h))
            draw.text((c * (cell[0] + 10) + 8, r * h + cell[1] + 6), w, fill=(27, 27, 27), font=font)
    sheet.save(OUT / "twins.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    chain()
    twins()
