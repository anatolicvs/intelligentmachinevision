"""Figures of the R2S2R lesson.

    MUJOCO_GL=egl python -m real2sim2real.r2s2r.figures --scene $IMV_DATA/real2sim2real/scenes/tabletop_r2s

writes assets/chain.svg and .png (the PNG needs rsvg-convert) and assets/looks.png.
"""
from __future__ import annotations

import argparse
import json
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
        slug="r2s-r2s2r-chain", title="Where the lessons of R2S2R act in this testbed",
        desc=("Top row: a scanned scene is exported and must pass the drop, grip and settle tests before a robot enters. "
              "Bottom row, from right to left: the expert records physics without a camera, each success is drawn under "
              "many looks, a policy trains on them, and the evaluation keeps unseen looks apart."),
        stages=(
            Stage("scene", ("Scanned scene",), "input", "cube_check", "assets, physics, roles", col=0, row=0),
            Stage("export", ("Export",), "step", "file_out", "scene.xml", col=1, row=0),
            Stage("gate", ("Qualify",), "guard", "shield", "drop, grip, settle", col=2, row=0),
            Stage("robot", ("Robot",), "target", "arm", "placed in the scene", col=3, row=0),
            Stage("expert", ("Expert",), "step", "gripper", "physics, no camera", col=3, row=1),
            Stage("looks", ("Looks",), "step", "light", "new colors, light", col=2, row=1),
            Stage("train", ("Policy",), "step", "network", "training", gpu=True, col=1, row=1),
            Stage("eval", ("Evaluation",), "guard", "chart", "unseen looks, intervals", col=0, row=1),
        ),
        edges=(Edge("scene", "export"), Edge("export", "gate"), Edge("gate", "robot", "PASS"), Edge("robot", "expert"),
               Edge("expert", "looks"), Edge("looks", "train"), Edge("train", "eval")),
        groups=(Group(("expert", "looks"), "New: demos.tidybot_relook"),),
        margin=150,
    )
    ff._write(fig, OUT / "chain", no_png=False, scale=2.0)


def looks(scene: Path) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image

    from ..core.bundle import SceneBundle
    from . import relook as L
    rdir = SceneBundle(scene).stage_dir("robot", "robot.tidybot")
    task = L.T.Task.from_json(json.loads((rdir / "task.json").read_text()))
    env = L.PhysicsOnly(rdir / task.raw["scene_xml"], task)
    L.T.run_episode(env, 3, record=True)
    q, view, tiles = env.track[len(env.track) // 2], L.Looks(env.m, [task.support], ("exterior", L.T.PREFIX + "wrist"), 224), []
    for seed, split in ((0, "clean"), (1, "train"), (2, "train"), (5, "train"), (3, "ood"), (4, "ood")):
        draws = (L.sample_look(np.random.default_rng([seed, k]), split) for k in range(50))
        view.set(next(x for x in draws if x["split"] == split))
        tiles.append(np.vstack(view.draw(q)))
    Image.fromarray(np.hstack(tiles)).save(OUT / "looks.png", optimize=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", type=Path)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    chain()
    if a.scene:
        looks(a.scene)
