"""Kinematics of the differential drive and of the 6-DoF SARA arm, and smooth joint interpolation.

Sources in ``third_party/turtlebot3-lime-isaac-sim``:
  - ``arm_fk``: the joint chain of the URDF
  - ``top_down_ik``: ``mission.py`` of Tutorial 13
  - ``cosine_blend``: ``update_arm`` of Tutorial 04

``dls_ik`` is damped least squares with a numerical Jacobian. ``quintic_blend`` is the minimum-jerk polynomial.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from . import constants as C


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angles [rad] to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def diff_drive_inverse(
    v: float,
    w: float,
    wheel_radius: float = C.WHEEL_RADIUS,
    wheel_base: float = C.WHEEL_BASE,
    max_wheel_speed: float = C.MAX_WHEEL_SPEED,
) -> Tuple[float, float]:
    """Wheel speeds (left, right) [rad/s] for the body speeds v [m/s] and w [rad/s].

    If one wheel exceeds ``max_wheel_speed``, both are scaled by the same factor. This keeps the curvature.
    """
    w_left = (v - 0.5 * w * wheel_base) / wheel_radius
    w_right = (v + 0.5 * w * wheel_base) / wheel_radius
    peak = max(abs(w_left), abs(w_right))
    if peak > max_wheel_speed and peak > 0.0:
        scale = max_wheel_speed / peak
        w_left *= scale
        w_right *= scale
    return float(w_left), float(w_right)


def diff_drive_forward(
    w_left: float,
    w_right: float,
    wheel_radius: float = C.WHEEL_RADIUS,
    wheel_base: float = C.WHEEL_BASE,
    turn_scrub: float = 1.0,
) -> Tuple[float, float]:
    """Body speeds (v [m/s], w [rad/s]) for the wheel speeds [rad/s].

    ``turn_scrub`` is the ratio of the yaw rate to the ideal yaw rate. Lime Tutorial 03 commanded 0.50 rad/s.
    It measured 0.50 rad/s with sphere colliders (1.0) and 0.44 rad/s with the cylinders of the URDF (0.88).
    """
    v = 0.5 * wheel_radius * (w_left + w_right)
    w = turn_scrub * wheel_radius * (w_right - w_left) / wheel_base
    return float(v), float(w)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Unit quaternion [w, x, y, z] of a 3x3 rotation matrix."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def arm_fk(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward kinematics of the 6-DoF SARA arm in ``base_footprint``.

    Axes and link lengths are those of the URDF chain. With all joints at zero the arm points straight up:
      - shoulder at ``(SHOULDER_X, 0, SHOULDER_Z)``
      - ``joint1``: yaw about +Z
      - ``joint2``: shoulder pitch about +Y (positive leans towards +X), then link ``L1``
      - ``joint3``: elbow pitch about +Y, then link ``L2``
      - ``joint4``: roll about the forearm
      - ``joint5``: wrist pitch about +Y, then link ``L3`` to the end effector
      - ``joint6``: roll about the tool axis

    Returns:
        ee_pos: ``(3,)`` end-effector position [m].
        ee_rot: ``(3, 3)`` end-effector rotation matrix.
        joint_positions: ``(5, 3)`` base, shoulder, elbow, wrist and end effector [m]. The base point is at the
            height of ``base_link``, below the shoulder.
    """
    q = np.asarray(q, dtype=np.float64)
    j1, j2, j3, j4, j5, j6 = q[:6]

    p_base = np.array([C.SHOULDER_X, 0.0, 0.06], dtype=np.float64)
    p_shoulder = np.array([C.SHOULDER_X, 0.0, C.SHOULDER_Z], dtype=np.float64)

    R1 = _rot_z(j1)
    R2 = R1 @ _rot_y(j2)
    p_elbow = p_shoulder + R2 @ np.array([0.0, 0.0, C.L1])

    R3 = R2 @ _rot_y(j3)
    p_wrist = p_elbow + R3 @ np.array([0.0, 0.0, C.L2])

    R4 = R3 @ _rot_z(j4)
    R5 = R4 @ _rot_y(j5)
    p_ee = p_wrist + R5 @ np.array([0.0, 0.0, C.L3])

    R_ee = R5 @ _rot_z(j6)
    chain = np.vstack([p_base, p_shoulder, p_elbow, p_wrist, p_ee])
    return p_ee, R_ee, chain


def top_down_ik(x: float, y: float, z: float, object_yaw: float = 0.0) -> np.ndarray | None:
    """Joint angles that put ``end_effector_link`` at (x, y, z) in ``base_footprint``, pointing straight down.

    Port of ``top_down_ik`` in ``mission.py`` (Lime Tutorial 13). Straight down means ``j2 + j3 + j5 = pi``.
    The fingers close across ``object_yaw``.
    Returns ``None`` if the point is out of reach or a joint would leave ``ARM_JOINT_LIMITS``.
    """
    j1 = math.atan2(y, x - C.SHOULDER_X)
    r = math.hypot(x - C.SHOULDER_X, y)
    dz = z + C.L3 - C.SHOULDER_Z
    c3 = (r * r + dz * dz - C.L1 * C.L1 - C.L2 * C.L2) / (2.0 * C.L1 * C.L2)
    if abs(c3) > 1.0:
        return None
    j3 = math.acos(c3)  # elbow up
    j2 = math.atan2(r, dz) - math.atan2(C.L2 * math.sin(j3), C.L1 + C.L2 * math.cos(j3))
    j5 = math.pi - j2 - j3
    j6 = (j1 - object_yaw + math.pi / 2.0) % math.pi - math.pi / 2.0
    joints = np.array([j1, j2, j3, 0.0, j5, j6], dtype=np.float64)
    if np.all((joints >= C.ARM_JOINT_LIMITS[:, 0]) & (joints <= C.ARM_JOINT_LIMITS[:, 1])):
        return joints
    return None


def arm_position_jacobian(q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """3x6 Jacobian of the end-effector position, from central differences."""
    q = np.asarray(q, dtype=np.float64)
    J = np.zeros((3, 6), dtype=np.float64)
    for i in range(6):
        dq = np.zeros(6, dtype=np.float64)
        dq[i] = eps
        p_plus, _, _ = arm_fk(q + dq)
        p_minus, _, _ = arm_fk(q - dq)
        J[:, i] = (p_plus - p_minus) / (2.0 * eps)
    return J


def dls_ik(
    q_init: np.ndarray,
    target_xyz: np.ndarray,
    max_iters: int = 80,
    damping: float = 0.05,
    step_scale: float = 0.6,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, float]:
    """Damped least squares IK for the end-effector position. Returns ``(q, position error in m)``."""
    q = np.asarray(q_init, dtype=np.float64).copy()
    target = np.asarray(target_xyz, dtype=np.float64)
    lo, hi = C.ARM_JOINT_LIMITS[:, 0], C.ARM_JOINT_LIMITS[:, 1]
    eye3 = np.eye(3, dtype=np.float64)
    err_norm = float("inf")
    for _ in range(max_iters):
        ee, _, _ = arm_fk(q)
        err = target - ee
        err_norm = float(np.linalg.norm(err))
        if err_norm < tol:
            break
        J = arm_position_jacobian(q)
        dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * eye3, err)
        q = np.clip(q + step_scale * dq, lo, hi)
    ee, _, _ = arm_fk(q)
    return q, float(np.linalg.norm(target - ee))


def cosine_blend(q_start: np.ndarray, q_end: np.ndarray, s: float) -> np.ndarray:
    """Cosine profile of Lime Tutorial 04. The speed is zero at s = 0 and s = 1.

    A jump of the arm target tips the robot: the tutorial measured up to 47 deg.
    """
    s = float(np.clip(s, 0.0, 1.0))
    alpha = 0.5 - 0.5 * math.cos(math.pi * s)
    return q_start + alpha * (q_end - q_start)


def quintic_blend(q_start: np.ndarray, q_end: np.ndarray, s: float) -> np.ndarray:
    """Minimum-jerk quintic profile. Speed and acceleration are zero at s = 0 and s = 1."""
    s = float(np.clip(s, 0.0, 1.0))
    alpha = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    return q_start + alpha * (q_end - q_start)
