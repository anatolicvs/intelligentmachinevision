"""The robot of the lesson: the Unitree Go1 quadruped of MuJoCo Menagerie, as plain leg geometry.

A character in animation is a skeleton: a tree of bones with lengths. A legged robot is the same tree.
This module holds the bone lengths of the Go1 legs and the two maps between joint angles and foot positions.

Source of the numbers: third_party/mujoco_menagerie/unitree_go1/go1.xml (BSD-3-Clause, Unitree Robotics),
lines 10 to 21 (joint ranges, force ranges, gains) and 79 to 201 (body offsets). A test compares each
number with the loaded model, so a change of the model cannot pass without notice.

Joint order, as in the model: FR, FL, RR, RL, each with abduction, thigh, calf.
Frames: x forward, y left, z up. A hip frame has its origin at the abduction joint of one leg.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MODEL_XML = REPO / "third_party" / "mujoco_menagerie" / "unitree_go1" / "scene.xml"

LEGS = ("FR", "FL", "RR", "RL")
PARTS = ("hip", "thigh", "calf")  # the model calls the abduction joint "hip" and the hip pitch joint "thigh"
JOINTS = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in PARTS)
ACTUATORS = tuple(f"{leg}_{part}" for leg in LEGS for part in PARTS)

HIP_OFFSETS = np.array([[0.1881, -0.04675, 0.0], [0.1881, 0.04675, 0.0],
                        [-0.1881, -0.04675, 0.0], [-0.1881, 0.04675, 0.0]])  # trunk frame, m
SIDE = np.array([-1.0, 1.0, -1.0, 1.0])  # -1 for a right leg, +1 for a left leg
ABDUCTION_OFFSET = 0.08  # m, from the abduction joint to the thigh joint, along y
THIGH_LENGTH = 0.213  # m
CALF_LENGTH = 0.213  # m
FOOT_RADIUS = 0.023  # m
JOINT_MIN = np.tile([-0.863, -0.686, -2.818], 4)  # rad
JOINT_MAX = np.tile([0.863, 4.501, -0.888], 4)  # rad
TORQUE_LIMIT = np.tile([23.7, 23.7, 35.55], 4)  # N m
KP = 100.0  # N m / rad, the gain of the position actuators
HOME = np.tile([0.0, 0.9, -1.8], 4)  # rad, the keyframe "home"
HOME_HEIGHT = 0.27  # m, trunk height of the keyframe "home"


def leg_fk(q):
    """Foot positions in the hip frames. q has shape (..., 4, 3); the result has the same shape, in meters.

    The thigh and the calf move in one plane. The abduction joint turns this plane about the x axis.
    """
    q = np.asarray(q, dtype=float)
    a, t, c = q[..., 0], q[..., 1], q[..., 2]
    x = -THIGH_LENGTH * np.sin(t) - CALF_LENGTH * np.sin(t + c)
    z_plane = -THIGH_LENGTH * np.cos(t) - CALF_LENGTH * np.cos(t + c)
    y_plane = SIDE * ABDUCTION_OFFSET
    y = y_plane * np.cos(a) - z_plane * np.sin(a)
    z = y_plane * np.sin(a) + z_plane * np.cos(a)
    return np.stack([x, y, z], axis=-1)


def leg_ik(p):
    """Joint angles (..., 4, 3) that put the feet at p (..., 4, 3), hip frames. The knee bends backward.

    A target out of reach is moved to the nearest reachable point.
    """
    p = np.asarray(p, dtype=float)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    y_plane = SIDE * ABDUCTION_OFFSET
    z_plane = -np.sqrt(np.maximum(y * y + z * z - ABDUCTION_OFFSET**2, 1e-12))
    a = np.arctan2(z, y) - np.arctan2(z_plane, y_plane)
    a = (a + np.pi) % (2.0 * np.pi) - np.pi
    reach = THIGH_LENGTH + CALF_LENGTH
    d2 = np.clip(x * x + z_plane * z_plane, (0.05 * reach) ** 2, (0.999 * reach) ** 2)
    cos_c = (d2 - THIGH_LENGTH**2 - CALF_LENGTH**2) / (2.0 * THIGH_LENGTH * CALF_LENGTH)
    c = -np.arccos(np.clip(cos_c, -1.0, 1.0))
    beta = np.arctan2(CALF_LENGTH * np.sin(c), THIGH_LENGTH + CALF_LENGTH * np.cos(c))
    t = np.arctan2(-x, -z_plane) - beta
    return np.stack([a, t, c], axis=-1)


def feet_in_trunk(q):
    """Foot positions in the trunk frame. q has shape (..., 12) or (..., 4, 3)."""
    q = np.asarray(q, dtype=float)
    q = q.reshape(q.shape[:-1] + (4, 3)) if q.shape[-1] == 12 else q
    return HIP_OFFSETS + leg_fk(q)


def available():
    """True when the robot model is on disk (the submodule mujoco_menagerie is present)."""
    return MODEL_XML.is_file()


def load_model():
    """The MuJoCo model of the Go1 on a flat floor."""
    import mujoco

    if not available():
        raise FileNotFoundError("the robot model is missing: run "
                                "`git submodule update --init third_party/mujoco_menagerie`")
    return mujoco.MjModel.from_xml_path(str(MODEL_XML))
