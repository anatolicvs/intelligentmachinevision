"""The arm: where the gripper is for given joint angles, and the joint angles for a grasp from above.

The arm has six turning joints. For a grasp from above it acts like a flat arm with two links:
joint 1 turns the arm toward the object, joints 2 and 3 set the distance and the height, joint 5
points the gripper down, and joint 6 turns the fingers across the object.

`top_down_ik` follows upstream `ros2_ws/src/lime_isaac_bringup/scripts/mission.py`, lines 52 to 71.
Upstream types the link lengths as numbers. Here they come from the joint origins of the URDF.
"""

import math

import numpy as np

from .model import ARM_JOINTS, rpy_matrix
from .urdf import load_facts

_FACTS = load_facts()
_J = _FACTS["joints"]


def _chain_offset(names):
    """Sum of the joint origins along a chain of joints with no rotation between them."""
    assert all(_J[n]["rpy"] == [0.0, 0.0, 0.0] for n in names), names
    return np.sum([_J[n]["xyz"] for n in names], axis=0)


_SHOULDER = _chain_offset(["base_joint", "base_fixed", "joint1", "joint2"])  # base_footprint -> axis of joint 2
SHOULDER_X, SHOULDER_Z = float(_SHOULDER[0]), float(_SHOULDER[2])  # m
L1 = float(_J["joint3"]["xyz"][2])  # m, joint 2 -> joint 3 (upper arm)
L2 = float(_chain_offset(["joint4", "joint5"])[2])  # m, joint 3 -> joint 5 (forearm)
L3 = float(_chain_offset(["joint6", "end_effector_joint"])[2])  # m, joint 5 -> end_effector_link
LIMITS = [(_J[n]["limit"]["lower"], _J[n]["limit"]["upper"]) for n in ARM_JOINTS]  # rad
CARRY = (0.0, -0.3, 1.2, 0.0, 1.0, 0.0)  # upstream mission.py:37: the object held high above the robot
REACH = (0.0, -0.6, 0.3, 0.0, 1.2, 0.0)  # upstream 04_hello_robot.py:63


def forward(angles, link="end_effector_link"):
    """Pose of `link` in the frame base_footprint for the six joint angles: (position, rotation matrix)."""
    values = dict(zip(ARM_JOINTS, angles))
    chain, name = [], link
    while name != "base_footprint":
        joint_name = next(n for n, j in _J.items() if j["child"] == name)
        chain.append(joint_name)
        name = _J[joint_name]["parent"]
    position, rotation = np.zeros(3), np.eye(3)
    for joint_name in reversed(chain):
        joint = _J[joint_name]
        position = position + rotation @ np.array(joint["xyz"])
        rotation = rotation @ rpy_matrix(joint["rpy"])
        if joint_name in values:
            rotation = rotation @ _axis_rotation(joint["axis"], values[joint_name])
    return position, rotation


def _axis_rotation(axis, angle):
    x, y, z = axis
    c, s, v = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return np.array([[c + x * x * v, x * y * v - z * s, x * z * v + y * s],
                     [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
                     [z * x * v - y * s, z * y * v + x * s, c + z * z * v]])


def top_down_ik(x, y, z, object_yaw=0.0, limits=LIMITS):
    """Joint angles that put end_effector_link at (x, y, z) in base_footprint, pointing straight down.

    The fingers close across an object whose long axis points along `object_yaw`.
    Returns None when the point is out of reach or a joint limit is in the way.
    """
    j1 = math.atan2(y, x - SHOULDER_X)
    r = math.hypot(x - SHOULDER_X, y)  # horizontal distance from the axis of joint 1
    dz = z + L3 - SHOULDER_Z  # the wrist is L3 above the gripper point
    c3 = (r * r + dz * dz - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)  # law of cosines
    if abs(c3) > 1.0:
        return None
    j3 = math.acos(c3)  # elbow up
    j2 = math.atan2(r, dz) - math.atan2(L2 * math.sin(j3), L1 + L2 * math.cos(j3))
    j5 = math.pi - j2 - j3  # the three tilt angles add up to 180 degrees: the gripper points down
    j6 = (j1 - object_yaw + math.pi / 2.0) % math.pi - math.pi / 2.0  # fingers across the object
    angles = [j1, j2, j3, 0.0, j5, j6]
    if all(lo <= a <= hi for a, (lo, hi) in zip(angles, limits)):
        return angles
    return None


def reach_limits(z, step=0.005):
    """Smallest and largest forward distance x (at y = 0) that `top_down_ik` reaches at height z."""
    xs = [x for x in np.arange(0.0, 0.6, step) if top_down_ik(float(x), 0.0, z) is not None]
    return (float(min(xs)), float(max(xs))) if xs else None
