"""MuJoCo images of the Asimov 1 lesson, rendered without a display (MUJOCO_GL=egl).

Run from the repository root (pixi environment pora):

    MUJOCO_GL=egl python -m integrations.asimov_1.demo

Writes three images:
    figures/01_robot.png  the upstream model at its zero pose, front and side, held by template PD gains
    figures/01_push.png   a forward push of 0.25 m/s: the PD posture throws the body backwards
    figures/01_gait.png   four poses of the planned pendulum walk at 0.4 m/s (kinematics only)
Each run also prints one line for each image.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from . import balance as B  # noqa: E402
from . import gait as G  # noqa: E402
from . import model as M  # noqa: E402

FIGURES = Path(__file__).resolve().parent / "figures"
W, H = 360, 480


def render(m, d, azimuth, lookat=None, distance=2.2):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat if lookat is not None else (d.qpos[0], d.qpos[1], 0.55)
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, -10.0
    with mujoco.Renderer(m, H, W) as r:
        r.update_scene(d, camera=cam)
        return r.render()


def strip(images, titles, name):
    fig, ax = plt.subplots(1, len(images), figsize=(2.6 * len(images), 3.6))
    for a, img, t in zip(np.atleast_1d(ax), images, titles):
        a.imshow(img)
        a.set_title(t, fontsize=8)
        a.axis("off")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=110)
    plt.close(fig)


def robot():
    kp, kd = B.template_gain_dicts()
    m = B.standing_model(kp, kd)
    d = mujoco.MjData(m)
    d.ctrl[:] = M.home_ctrl(m)
    for _ in range(200):
        mujoco.mj_step(m, d)
    strip([render(m, d, 180.0), render(m, d, 90.0)], ["front, after 1 s of PD", "side"], "01_robot.png")
    print(f"01_robot.png: pelvis height after 1 s {d.qpos[2]:.3f} m")


def push(v=0.25):
    kp, kd = B.template_gain_dicts()
    m = B.standing_model(kp, kd)
    d = mujoco.MjData(m)
    d.ctrl[:] = M.home_ctrl(m)
    d.qvel[0] = v
    mujoco.mj_forward(m, d)
    shots, titles, times = [], [], (0.0, 0.4, 1.4, 2.2, 2.8)
    for t in times:
        while d.time < t - 1e-9:
            mujoco.mj_step(m, d)
        shots.append(render(m, d, 90.0, lookat=(0.0, 0.0, 0.5), distance=2.4))
        titles.append(f"t = {d.time:.1f} s, pelvis {d.qpos[2]:.2f} m")
    strip(shots, titles, "01_push.png")
    print(f"01_push.png: push {v} m/s, pelvis at {d.qpos[2]:.3f} m after {d.time:.1f} s")


def gait():
    m = M.load()
    plan = G.Plan(step=0.20, period=0.5, height=0.62, width=0.217, cop=0.037)
    refs, qs, worst = G.plan_trajectory(plan, steps=4, m=m)
    d = mujoco.MjData(m)
    shots, titles = [], []
    for i in (100, 150, 200, 250):
        d.qpos[:] = qs[i]
        mujoco.mj_forward(m, d)
        shots.append(render(m, d, 120.0, lookat=(qs[i][0], qs[i][1], 0.5), distance=2.0))
        titles.append(f"t = {refs[i]['t']:.2f} s, {refs[i]['stance']} stance")
    strip(shots, titles, "01_gait.png")
    print(f"01_gait.png: pose solver residual {worst:.1e} m")


def main():
    robot()
    push()
    gait()


if __name__ == "__main__":
    main()
