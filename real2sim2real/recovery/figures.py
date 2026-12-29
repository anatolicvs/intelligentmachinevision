"""Pictures of the recovery lesson: the chart of the results file and a photo strip of one recovery (ours, Apache-2.0).

    pixi run --frozen python -m real2sim2real.recovery.figures            # the chart (needs matplotlib)
    $IMV_DATA/real2sim2real/envs/core/bin/python -m real2sim2real.recovery.figures \\
        --scene $IMV_DATA/real2sim2real/scenes/openarm_truth               # the photo strip (needs MuJoCo)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "recovery_openarm_truth.json"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LINES = (("look_first", "look before the first try", "#257de0"), ("skill@0", "stale try, then skill", "#f47230"),
         ("repeat@0", "stale try, then blind repeat", "#00b894"), ("first", "stale try only", "#f2a600"))


def chart(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = json.loads(RESULTS.read_text())["summary"]["by_shift"]
    x = [r["shift_m"] * 100 for r in s]
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=160)
    for key, label, color in LINES:
        y = [100 * r[key]["rate"] for r in s]
        ax.fill_between(x, *(np.array([[100 * v for v in r[key]["wilson95"]] for r in s]).T), color=color, alpha=0.10, linewidth=0)
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=label)
        ax.annotate(label, (x[-1], y[-1]), xytext=(12, 0), textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set_xticks(x, [f"{v:g}" for v in x])
    ax.set(ylim=(0, 104), xlim=(-0.2, 10.2))
    ax.set_xlabel("distance between the scanned and the real place of the object (cm)", color=SOFT)
    ax.set_ylabel("picks that succeed (%)", color=SOFT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SOFT, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, labelcolor=SOFT, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, facecolor="white")
    print(out)


def strip(robot_dir: Path, out: Path, seed: int = 1, shift: float = 0.08) -> None:
    """Start, failed try, failed state, new grasp, result: five pictures of one episode."""
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from . import pick as R
    w, stale, _ = R.begin(robot_dir, seed, shift)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = w.d.body(w.target).xpos + [0, 0, 0.05]
    cam.distance, cam.elevation = 0.85, -22.0
    cam.azimuth = float(np.degrees(w.task["pedestal"]["yaw"])) + (110.0 if w.side == "left" else -110.0)
    shots = []
    with mujoco.Renderer(w.m, 360, 480) as r:
        def snap(text):
            r.update_scene(w.d, camera=cam)
            shots.append((text, r.render().copy()))
        snap("the tin has moved")
        plan = R.plan_pick(w, stale)
        R.grasp(w, plan)
        first = R.verify(w)
        snap(f"failure: {first['failure']}")
        R.retreat(w)
        snap("go back, look again")
        side, (_, (pre, grip, up)) = R.plan_skill(w, R.look(w, 0.0, None))
        w.side = side
        R._to(w, pre, secs=1.5)
        R._to(w, grip, secs=1.0)
        snap("new grasp")
        R._to(w, secs=0.3)
        R._to(w, finger=R.O.FINGER_SQUEEZE[side], secs=0.8)
        R._to(w, up, secs=1.5, payload=float(w.m.body_subtreemass[w.m.body(w.target).id]))
        R._to(w, secs=1.0)
        last = R.verify(w)
        snap(f"verified: {last['failure']}")
    if first["success"] or not last["success"]:
        raise RuntimeError(f"seed {seed} does not show a recovery: {first['failure']}, {last['failure']}")
    h, wd = shots[0][1].shape[:2]
    img = Image.new("RGB", (wd * len(shots), h + 40), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for i, (text, a) in enumerate(shots):
        img.paste(Image.fromarray(a), (i * wd, 0))
        draw.text((i * wd + 12, h + 8), f"{i + 1}. {text}", fill=INK, font=font)
    img.save(out)
    print(out)


def main() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", type=Path, help="scene folder with the robot stage; without it the chart")
    a = ap.parse_args()
    (HERE / "assets").mkdir(exist_ok=True)
    if a.scene is None:
        chart(HERE / "assets" / "success.png")
    else:
        from ..core.bundle import SceneBundle
        strip(SceneBundle(a.scene).stage_dir("robot"), HERE / "assets" / "strip.png")


if __name__ == "__main__":
    main()
