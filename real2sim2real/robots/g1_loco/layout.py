"""Joint groups, default pose, timing and the observation layout of the G1 walking policy.

NumPy only, so the training task (JAX), the CPU player and the tests share one definition.
The default pose and the observation terms follow the G1 joystick task of MuJoCo Playground
(rss2025/mujoco_playground/_src/locomotion/g1/joystick.py and the "knees_bent" key of
scene_mjx_feetonly_flat_terrain.xml, Apache-2.0). Change: the policy acts on legs and waist only.
It still sees the arm joints, because the arms move the centre of mass.
"""
from __future__ import annotations

import numpy as np

SIDES = ("left", "right")
LEG_JOINTS = tuple(f"{s}_{j}_joint" for s in SIDES
                   for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
ARM_JOINTS = tuple(f"{s}_{j}_joint" for s in SIDES
                   for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                             "wrist_roll", "wrist_pitch", "wrist_yaw"))
HAND_JOINTS = tuple(f"{s}_hand_{j}_joint" for s in SIDES
                    for j in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"))
POLICY_JOINTS = LEG_JOINTS + WAIST_JOINTS      # 15 actions
BODY_JOINTS = POLICY_JOINTS + ARM_JOINTS       # the 29 joints of the G1 without hands

# "knees_bent" of the Playground G1 scene; hands open (all finger joints at 0).
BASE_HEIGHT = 0.755
_LEG = (-0.312, 0.0, 0.0, 0.669, -0.363, 0.0)
DEFAULT_POSE: dict[str, float] = {
    **dict(zip(LEG_JOINTS, _LEG + _LEG)),
    **dict(zip(WAIST_JOINTS, (0.0, 0.0, 0.073))),
    **dict(zip(ARM_JOINTS, (0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0))),
    **{j: 0.0 for j in HAND_JOINTS},
}

CTRL_DT = 0.02          # policy rate 50 Hz
SIM_DT = 0.002          # physics step
N_SUBSTEPS = int(round(CTRL_DT / SIM_DT))
ACTION_SCALE = 0.5      # target = default + 0.5 * action

# Velocity commands for indoor walking (vx and vy in m/s, yaw rate in rad/s), body frame of the pelvis.
CMD_LOW = np.array([-0.5, -0.3, -0.8])
CMD_HIGH = np.array([0.8, 0.3, 0.8])
STAND_EPS = 0.1         # a command with a norm below this value means "stand still"

# Gait clock: two phases in [-pi, pi). Walking starts at (0, pi); standing holds (pi, pi), both feet down.
GAIT_FREQ_RANGE = (1.25, 1.5)
PLAYER_GAIT_FREQ = 1.375
WALK_PHASE0 = np.array([0.0, np.pi])
STAND_PHASE = np.array([np.pi, np.pi])

# Observation of the policy, in this order. Noise: uniform, half-width = scale (training only).
OBS_FIELDS: tuple[tuple[str, int], ...] = (
    ("local_linvel", 3),     # velocimeter at imu_in_pelvis
    ("gyro", 3),             # gyro at imu_in_pelvis
    ("gravity", 3),          # gravity direction in the pelvis IMU frame
    ("command", 3),          # vx, vy, yaw rate
    ("q_policy", 15),        # leg and waist angles minus default
    ("dq_policy", 15),       # leg and waist velocities
    ("q_arm", 14),           # arm angles minus default
    ("dq_arm", 14),          # arm velocities
    ("last_action", 15),
    ("phase", 4),            # cos(phase), sin(phase)
)
OBS_SIZE = sum(n for _, n in OBS_FIELDS)
OBS_NOISE = {"local_linvel": 0.1, "gyro": 0.2, "gravity": 0.05,
             "q_policy": 0.03, "dq_policy": 1.5, "q_arm": 0.03, "dq_arm": 1.5}


def obs_slices() -> dict[str, slice]:
    out, i = {}, 0
    for name, n in OBS_FIELDS:
        out[name] = slice(i, i + n)
        i += n
    return out


def is_stand(cmd) -> bool:
    return float(np.linalg.norm(np.asarray(cmd, dtype=np.float64))) < STAND_EPS


def initial_phase(cmd) -> np.ndarray:
    return STAND_PHASE.copy() if is_stand(cmd) else WALK_PHASE0.copy()


def advance_phase(phase: np.ndarray, cmd, phase_dt: float) -> np.ndarray:
    """One control step of the gait clock: phase(t+1) from phase(t) and command(t), as in the training task."""
    if is_stand(cmd):
        return STAND_PHASE.copy()
    if np.allclose(phase, STAND_PHASE):
        phase = WALK_PHASE0.copy()
    p = phase + phase_dt
    return np.fmod(p + np.pi, 2 * np.pi) - np.pi


def pack_obs(parts: dict[str, np.ndarray]) -> np.ndarray:
    """Concatenate the observation terms in the order of OBS_FIELDS (float32)."""
    vec = []
    for name, n in OBS_FIELDS:
        v = np.asarray(parts[name], dtype=np.float64).reshape(-1)
        if v.size != n:
            raise ValueError(f"{name}: size {v.size}, expected {n}")
        vec.append(v)
    return np.concatenate(vec).astype(np.float32)
