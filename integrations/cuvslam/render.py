# SPDX-License-Identifier: Apache-2.0
"""Render a stereo camera rig with an IMU and exact ground truth in a MuJoCo room.

The rig frame is the left camera in the OpenCV convention (x right, y down, z forward). The IMU sits at the rig
origin with the same axes, so rig_from_imu is the identity. The world frame of MuJoCo has z up.

One sequence is a folder:
  left/000000.png ... right/000000.png   8-bit grayscale frames
  frames.csv                              frame index, time in ns
  imu.csv                                 time in ns, gyro x y z (rad/s), accel x y z (m/s^2), IMU frame
  gt.npy                                  (N, 4, 4) world_from_rig at the frame times
  meta.json                               intrinsics, baseline, IMU noise, condition

Usage (MUJOCO_GL=egl), with the Python of the drone lesson environment:
  python -m integrations.cuvslam.render --out DIR --condition rich --seed 0
  python -m integrations.cuvslam.render --all --seeds 5 --out PARENT --workers 32
"""
from __future__ import annotations

import os

# One BLAS thread for each worker process: set before NumPy loads.
# ruff: noqa: E402
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import dataclasses
import json
import pathlib

import numpy as np

from integrations.cuvslam import metrics
from integrations.vipe.drone import gt_metrics

WIDTH, HEIGHT, FOVY_DEG = 640, 480, 70.0
BASELINE_M = 0.12
CAMERA_HZ, IMU_HZ = 30, 200
# IMU noise of an ADIS16448, the IMU of the EuRoC MAV data set (Burri et al., IJRR 2016, sensor.yaml).
IMU_NOISE = {"gyroscope_noise_density": 1.6968e-04, "gyroscope_random_walk": 1.9393e-05,
             "accelerometer_noise_density": 2.0e-03, "accelerometer_random_walk": 3.0e-03}


@dataclasses.dataclass(frozen=True)
class Condition:
    name: str
    texture: str = "rich"      # rich: patterned walls and many objects; sparse: plain walls and floor
    speed: float = 1.0         # the same path, flown this many times faster
    light_steps: bool = False  # the light jumps between 30 % and 130 % every 1.5 s
    blur_subframes: int = 1    # frames averaged over the exposure time (motion blur)
    exposure_s: float = 0.0
    duration_s: float = 30.0


CONDITIONS = {c.name: c for c in [
    Condition("rich"),
    Condition("sparse", texture="sparse"),
    Condition("fast2x", speed=2.0),
    Condition("fast3x", speed=3.0),
    Condition("light", light_steps=True),
    Condition("blur", blur_subframes=6, exposure_s=0.025, speed=2.0),
]}


def focal_px() -> float:
    return HEIGHT / 2 / np.tan(np.radians(FOVY_DEG) / 2)


def scene_xml(texture: str, seed: int = 0) -> str:
    """The room: 12 m x 12 m x 4 m, walls and floor with or without pattern, boxes and pillars."""
    rng = np.random.default_rng(seed)
    if texture == "rich":
        tex = ('<texture name="floor" type="2d" builtin="checker" rgb1=".55 .5 .45" rgb2=".2 .22 .25" width="512" '
               'height="512" mark="random" random="0.08" markrgb=".9 .9 .9"/>'
               '<texture name="wall" type="2d" builtin="checker" rgb1=".7 .3 .2" rgb2=".25 .3 .6" width="512" '
               'height="512" mark="random" random="0.12" markrgb="1 1 1"/>'
               '<texture name="obj" type="2d" builtin="checker" rgb1=".1 .6 .3" rgb2=".9 .85 .2" width="256" '
               'height="256" mark="random" random="0.2" markrgb="0 0 0"/>')
        mats = ('<material name="floor" texture="floor" texrepeat="12 12"/>'
                '<material name="wall" texture="wall" texrepeat="6 2"/>'
                '<material name="obj" texture="obj" texrepeat="2 2"/>')
        n_obj = 40
    else:
        tex = ""
        mats = ('<material name="floor" rgba=".55 .55 .55 1"/>'
                '<material name="wall" rgba=".75 .75 .72 1"/>'
                '<material name="obj" rgba=".4 .45 .5 1"/>')
        n_obj = 4
    objs = []
    for i in range(n_obj):
        ang = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(3.8, 5.4)
        x, y = rad * np.cos(ang), rad * np.sin(ang)
        h = rng.uniform(0.3, 2.2)
        if i % 3 == 0:
            objs.append(f'<geom type="cylinder" size="{rng.uniform(.1, .3):.2f} {h / 2:.2f}" '
                        f'pos="{x:.2f} {y:.2f} {h / 2:.2f}" material="obj"/>')
        else:
            s = rng.uniform(0.15, 0.5, size=3)
            objs.append(f'<geom type="box" size="{s[0]:.2f} {s[1]:.2f} {h / 2:.2f}" pos="{x:.2f} {y:.2f} {h / 2:.2f}" '
                        f'euler="0 0 {rng.uniform(0, 180):.0f}" material="obj"/>')
    # Camera axes in the rig body: MuJoCo cameras look along -z with y up; the rig is OpenCV (y down, z forward).
    cam_quat = "0 1 0 0"
    return f"""<mujoco model="cuvslam_room">
  <visual><global offwidth="{WIDTH}" offheight="{HEIGHT}"/><quality shadowsize="2048"/>
    <headlight ambient=".25 .25 .25" diffuse=".2 .2 .2"/></visual>
  <asset>{tex}{mats}</asset>
  <worldbody>
    <light name="sun" pos="0 0 3.8" dir="0 0 -1" diffuse=".8 .8 .8" castshadow="true"/>
    <light name="fill" pos="3 -3 3" dir="-1 1 -1" diffuse=".3 .3 .3" castshadow="false"/>
    <geom type="plane" size="6 6 .1" material="floor"/>
    <geom type="box" size="6 .05 2" pos="0 6 2" material="wall"/>
    <geom type="box" size="6 .05 2" pos="0 -6 2" material="wall"/>
    <geom type="box" size=".05 6 2" pos="6 0 2" material="wall"/>
    <geom type="box" size=".05 6 2" pos="-6 0 2" material="wall"/>
    {''.join(objs)}
    <body name="rig" mocap="true">
      <camera name="left" pos="0 0 0" quat="{cam_quat}" fovy="{FOVY_DEG}"/>
      <camera name="right" pos="{BASELINE_M} 0 0" quat="{cam_quat}" fovy="{FOVY_DEG}"/>
    </body>
  </worldbody>
</mujoco>"""


def _base_rotation(yaw: float) -> np.ndarray:
    """OpenCV camera axes that look horizontally along the yaw direction, with y pointing down."""
    f = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, f)
    return np.stack([x, y, f], axis=1)


def rig_pose(t: float, seed: int = 0) -> np.ndarray:
    """world_from_rig of the path at time t (s): a Lissajous loop, a slow turn and small pitch and roll.

    The seed shifts the phases, so each seed flies another loop through the same room."""
    a, b = 1.7 * seed, 2.3 * seed
    pos = np.array([2.4 * np.sin(0.21 * t + a), 1.9 * np.sin(0.29 * t + 0.6 + b), 1.4 + 0.25 * np.sin(0.47 * t + a)])
    yaw = 0.35 * t + 0.9 * np.sin(0.17 * t + b) + a
    tilt = np.array([0.12 * np.sin(0.53 * t), 0.0, 0.08 * np.sin(0.41 * t + 1.0)])
    pose = np.eye(4)
    pose[:3, :3] = _base_rotation(yaw) @ metrics.so3_exp(tilt)
    pose[:3, 3] = pos
    return pose


def _log_so3(rot: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(rot) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    return v / 2 if th < 1e-9 else th / (2 * np.sin(th)) * v


def imu_truth(t: float, speed: float, seed: int = 0, h: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Exact angular rate and specific force in the IMU frame at time t, for a path flown `speed` times faster."""
    def pose(s):
        return rig_pose(speed * s, seed)
    p0, pm, pp = pose(t), pose(t - h), pose(t + h)
    acc_world = (pp[:3, 3] - 2 * p0[:3, 3] + pm[:3, 3]) / h ** 2
    gyro = _log_so3(pm[:3, :3].T @ pp[:3, :3]) / (2 * h)
    accel = p0[:3, :3].T @ (acc_world - metrics.GRAVITY)
    return gyro, accel


def imu_stream(duration_s: float, speed: float, seed: int) -> dict:
    """IMU samples with white noise and bias random walk, at IMU_HZ; the seed picks the path and the noise."""
    rng = np.random.default_rng(1000 + seed)
    dt = 1.0 / IMU_HZ
    t = np.arange(0.0, duration_s + 1e-9, dt)
    gyro_true, accel_true = np.zeros((len(t), 3)), np.zeros((len(t), 3))
    for k, tk in enumerate(t):
        gyro_true[k], accel_true[k] = imu_truth(tk, speed, seed)
    sg = IMU_NOISE["gyroscope_noise_density"] / np.sqrt(dt)
    sa = IMU_NOISE["accelerometer_noise_density"] / np.sqrt(dt)
    bg = np.cumsum(rng.normal(size=(len(t), 3)) * IMU_NOISE["gyroscope_random_walk"] * np.sqrt(dt), axis=0)
    ba = np.cumsum(rng.normal(size=(len(t), 3)) * IMU_NOISE["accelerometer_random_walk"] * np.sqrt(dt), axis=0)
    return {"t": t, "gyro": gyro_true + bg + sg * rng.normal(size=(len(t), 3)),
            "accel": accel_true + ba + sa * rng.normal(size=(len(t), 3)),
            "gyro_true": gyro_true, "accel_true": accel_true}


def _set_rig(model, data, pose: np.ndarray) -> None:
    import mujoco
    data.mocap_pos[0] = pose[:3, 3]
    q = metrics.matrix_to_quat_xyzw(pose[:3, :3])
    data.mocap_quat[0] = [q[3], q[0], q[1], q[2]]
    mujoco.mj_forward(model, data)


def render_sequence(out: pathlib.Path, cond: Condition, seed: int = 0) -> dict:
    import mujoco
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    (out / "left").mkdir(exist_ok=True)
    (out / "right").mkdir(exist_ok=True)
    model = mujoco.MjModel.from_xml_string(scene_xml(cond.texture, seed))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    sun = model.light("sun").id
    base_diffuse = model.light_diffuse[sun].copy()
    n = int(round(cond.duration_s * CAMERA_HZ))
    times = np.arange(n) / CAMERA_HZ
    gt = np.zeros((n, 4, 4))
    rows = ["frame,t_ns"]
    for i, t in enumerate(times):
        gt[i] = rig_pose(cond.speed * t, seed)
        if cond.light_steps:
            level = 0.3 if int(t / 1.5) % 2 else 1.3
            model.light_diffuse[sun] = base_diffuse * level
        for side in ("left", "right"):
            acc = np.zeros((HEIGHT, WIDTH))
            k = max(cond.blur_subframes, 1)
            for j in range(k):
                ts = t - cond.exposure_s * (k - 1 - j) / max(k - 1, 1) if k > 1 else t
                _set_rig(model, data, rig_pose(cond.speed * ts, seed))
                renderer.update_scene(data, camera=side)
                rgb = renderer.render().astype(float)
                acc += rgb @ [0.299, 0.587, 0.114]
            Image.fromarray(np.clip(acc / k, 0, 255).astype(np.uint8)).save(out / side / f"{i:06d}.png")
        rows.append(f"{i},{int(round(t * 1e9))}")
    imu = imu_stream(cond.duration_s, cond.speed, seed)
    (out / "frames.csv").write_text("\n".join(rows) + "\n")
    lines = ["t_ns,gx,gy,gz,ax,ay,az"]
    for k in range(len(imu["t"])):
        g, a = imu["gyro"][k], imu["accel"][k]
        lines.append(f"{int(round(imu['t'][k] * 1e9))},{g[0]:.9g},{g[1]:.9g},{g[2]:.9g},{a[0]:.9g},{a[1]:.9g},{a[2]:.9g}")
    (out / "imu.csv").write_text("\n".join(lines) + "\n")
    np.save(out / "gt.npy", gt)
    meta = {"condition": dataclasses.asdict(cond), "width": WIDTH, "height": HEIGHT, "fx": focal_px(),
            "fy": focal_px(), "cx": (WIDTH - 1) / 2, "cy": (HEIGHT - 1) / 2, "baseline_m": BASELINE_M,
            "camera_hz": CAMERA_HZ, "imu_hz": IMU_HZ, "imu_noise": IMU_NOISE, "frames": n,
            "path_length_m": gt_metrics.path_length(gt), "seed": seed, "mujoco": mujoco.__version__}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def _job(args) -> dict:
    out, name, seed, duration = args
    out = pathlib.Path(out)
    if (out / "meta.json").exists():
        return json.loads((out / "meta.json").read_text())
    cond = CONDITIONS[name]
    if duration:
        cond = dataclasses.replace(cond, duration_s=duration)
    return render_sequence(out, cond, seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, required=True, help="the sequence folder; with --all, the parent folder")
    ap.add_argument("--condition", choices=sorted(CONDITIONS), default="rich")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, help="override the duration in seconds")
    ap.add_argument("--all", action="store_true", help="every condition with seeds 0 .. SEEDS-1: OUT/CONDITION-sSEED")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if not args.all:
        meta = _job((args.out, args.condition, args.seed, args.duration))
        print(json.dumps({k: meta[k] for k in ("frames", "path_length_m", "fx")}))
        return
    import multiprocessing as mp
    import time

    jobs = [(str(args.out / f"{c}-s{s}"), c, s, args.duration) for c in CONDITIONS for s in range(args.seeds)]
    jobs.sort(key=lambda j: -CONDITIONS[j[1]].blur_subframes)  # the slow blur renders first
    start = time.time()
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        metas = pool.map(_job, jobs, chunksize=1)
    print(json.dumps({"sequences": len(metas), "seconds": round(time.time() - start, 1)}))


if __name__ == "__main__":
    main()
