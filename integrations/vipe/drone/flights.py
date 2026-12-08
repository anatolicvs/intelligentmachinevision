"""Flights of the Skydio X2 for the ViPE ground-truth test: four scripted motions and the trained PPO policy.

Own code. A flight is a list of X2 body poses, one for each video frame, plus the gate layout.

Scripted motions (no physics: the body is placed at each frame). They isolate the claim of Task 5:
  yaw       pure turn about the optical centre of the front camera: 80 degrees, no translation at all
  forward   2.5 m along the camera axis, no turn
  sideways  2.0 m to the image right, no turn
  hover     a drift of 2 cm and 0.5 degrees, as a hovering drone shows
Each seed draws a new start point (x 0.8 to 1.6 m, y -0.4 to 0.4 m, z 0.9 to 1.3 m) and a new heading
(-10 to 10 degrees from the course direction -x). The gates stay on the fixed rotated track.

PPO (one frame for each policy step, 50 frames each second): the stage-B policy of integrations/drone_mujoco/rl/ flies a
random rotated track with a random condition (mass, motors, wind, turbulence, sensor noise), exactly as the
random mode of integrations/drone_mujoco/rl/video.py draws it. The flight ends at the finish or at a crash.

Body frame facts (course.py): the X2 nose points along body -x; a yaw of 0 points the nose along world -x.
The front camera sits at FRONT_CAMERA_POS in the body frame and looks along the nose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SCRIPTED = ("yaw", "forward", "sideways", "hover")
MOTIONS = ("ppo",) + SCRIPTED
FPS = 25  # scripted motions; a PPO flight keeps every policy step (50 Hz), see ppo()
SCRIPTED_FRAMES = 120  # 4.76 s at 25 frames per second
YAW_SPAN_DEG = 80.0
FORWARD_M = 2.5
SIDEWAYS_M = 2.0
HOVER_M = 0.02
HOVER_DEG = 0.5
FRONT_CAMERA_POS_BODY = np.array([-0.165, 0.0, 0.06])  # course.FRONT_CAMERA_POS; checked by a test
MOTION_ID = {m: i for i, m in enumerate(MOTIONS)}


@dataclass
class Flight:
    """X2 body poses at the video frames, the gates, and what happened."""

    motion: str
    seed: int
    fps: int
    qpos: np.ndarray  # (N, 7): body position (3) and quaternion w, x, y, z (4)
    layout: list[dict]
    info: dict = field(default_factory=dict)


def yaw_matrix(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def body_from_camera(p_cam: np.ndarray, yaw: float) -> np.ndarray:
    """Body position that puts the front camera at p_cam for a body yaw (no roll, no pitch)."""
    return p_cam - yaw_matrix(yaw) @ FRONT_CAMERA_POS_BODY


def scripted(motion: str, seed: int, n_frames: int = SCRIPTED_FRAMES) -> Flight:
    """Camera path of one scripted motion. The camera centre follows the path exactly."""
    from integrations.drone_mujoco.scene import course as C

    if motion not in SCRIPTED:
        raise ValueError(f"motion must be one of {SCRIPTED}, not {motion!r}")
    rng = np.random.default_rng([MOTION_ID[motion], seed])
    p0 = np.array([rng.uniform(0.8, 1.6), rng.uniform(-0.4, 0.4), rng.uniform(0.9, 1.3)])
    yaw0 = math.radians(rng.uniform(-10.0, 10.0))
    tau = np.linspace(0.0, 1.0, n_frames)
    t = np.arange(n_frames) / FPS
    nose = yaw_matrix(yaw0) @ np.array([-1.0, 0.0, 0.0])  # camera axis in the world
    right = yaw_matrix(yaw0) @ np.array([0.0, 1.0, 0.0])  # image right in the world
    if motion == "yaw":
        yaws = yaw0 + math.radians(YAW_SPAN_DEG) * (tau - 0.5)
        cams = np.repeat(p0[None], n_frames, axis=0)
    elif motion == "forward":
        yaws = np.full(n_frames, yaw0)
        cams = p0 + FORWARD_M * tau[:, None] * nose
    elif motion == "sideways":
        yaws = np.full(n_frames, yaw0)
        cams = p0 + SIDEWAYS_M * (tau[:, None] - 0.5) * right
    else:  # hover
        freq = rng.uniform(0.2, 0.6, 4)
        phase = rng.uniform(0.0, 2 * math.pi, 4)
        wobble = np.sin(2 * math.pi * freq[None] * t[:, None] + phase[None])  # (N, 4)
        cams = p0 + HOVER_M * wobble[:, :3]
        yaws = yaw0 + math.radians(HOVER_DEG) * wobble[:, 3]
    qpos = np.zeros((n_frames, 7))
    for k in range(n_frames):
        qpos[k, :3] = body_from_camera(cams[k], yaws[k])
        qpos[k, 3:] = yaw_quat(yaws[k])
    info = {"camera_start": p0.tolist(), "yaw0_deg": math.degrees(yaw0), "seconds": (n_frames - 1) / FPS}
    return Flight(motion, seed, FPS, qpos, C.gate_layout("fixed", True), info)


def ppo(seed: int, policy: str) -> Flight:
    """One flight of a trained policy on the random track of `seed` (as rl/video.py with --random-seed)."""
    from integrations.drone_mujoco.rl.evaluate import make_policy
    from integrations.drone_mujoco.rl.x2_gate_env import BatchX2GateEnv, eval_config
    from integrations.drone_mujoco.scene import course as C

    env = BatchX2GateEnv(1, eval_config("randomized"), seed=seed, auto_reset=False)
    layout = C.gate_layout("random", True, seed)
    cond = env.sample_condition(np.random.default_rng(seed))
    env.force_next(0, layout=layout, condition=cond)
    obs = env.reset(seed=seed)
    act, reset = make_policy(policy, 1)
    reset()
    fps = round(env.cfg.policy_hz)  # 50 Hz: a racing flight of 2 s gives about 100 frames
    frames, steps, info = [env.datas[0].qpos[:7].copy()], 0, {}
    while True:
        obs, _, term, trunc, info = env.step(act(obs))
        steps += 1
        frames.append(env.datas[0].qpos[:7].copy())
        if term[0] or trunc[0]:
            break
    out = {
        "success": bool(info["success"][0]),
        "crash_kind": str(info["crash_kind"][0]),
        "gates": int(info["gates"][0]),
        "seconds": float(info["time_s"][0]),
        "mean_wind_ms": float(np.linalg.norm(cond["mean_wind"])),
        "policy_hz": float(env.cfg.policy_hz),
    }
    return Flight("ppo", seed, fps, np.array(frames), layout, out)
