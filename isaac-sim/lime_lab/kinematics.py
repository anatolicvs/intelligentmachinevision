"""Differential-drive & 6-DoF SARA arm kinematics, IK, and smooth interpolation.

Combines:
  - Differential-drive wheel kinematics (Lime Tutorials 03, 04, 06)
  - Analytical ``top_down_ik`` for the Lime 6-DoF SARA arm (Lime Tutorial 13)
  - Exact matching 6-DoF Forward Kinematics ``arm_fk``
  - Numerical Damped Least Squares IK (transferred from ``robot_control_mdps/``)
  - Smooth cosine (Lime Tutorial 04) and quintic-spline (``robot_control_mdps/``)
    trajectory interpolation to prevent mobile-base nose-tipping.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from . import constants as C


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


# --- Differential drive -------------------------------------------------------

def diff_drive_inverse(
    v: float,
    w: float,
    wheel_radius: float = C.WHEEL_RADIUS,
    wheel_base: float = C.WHEEL_BASE,
    max_wheel_speed: float = C.MAX_WHEEL_SPEED,
) -> Tuple[float, float]:
    """Map chassis (v [m/s], w [rad/s]) to clipped wheel speeds (w_left, w_right) [rad/s]."""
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
    """Map wheel angular speeds (w_left, w_right) [rad/s] to chassis (v, w).

    ``turn_scrub`` models tyre-floor line contact scrub from Tutorial 03:
      - sphere collider (tuned): ``turn_scrub = 1.0`` (exact 0.50 rad/s)
      - cylinder collider (raw URDF): ``turn_scrub = 0.88`` (~12% slower turns)
    """
    v = 0.5 * wheel_radius * (w_left + w_right)
    w = turn_scrub * wheel_radius * (w_right - w_left) / wheel_base
    return float(v), float(w)


# --- 6-DoF OpenManipulator SARA arm FK & IK -----------------------------------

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
    """Convert a 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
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
    """Forward kinematics of the 6-DoF SARA arm in ``base_footprint`` frame.

    Matches the exact kinematic chain used by Tutorial 13's ``top_down_ik``:
      - shoulder origin: ``(SHOULDER_X, 0, SHOULDER_Z)``
      - ``joint1``: yaw about +Z
      - ``joint2``: pitch forward from +Z toward +X (rotation about +Y)
      - ``joint3``: elbow pitch (rotation about +Y), link length ``L1`` then ``L2``
      - ``joint4``: forearm roll about local link axis (+Z)
      - ``joint5``: wrist pitch (rotation about +Y), link length ``L3`` to EE
      - ``joint6``: tool roll about local EE axis (+Z)

    Returns:
        ee_pos: ``(3,)`` end-effector position in ``base_footprint`` [m].
        ee_rot: ``(3, 3)`` end-effector rotation matrix in ``base_footprint``.
        joint_positions: ``(5, 3)`` 3D positions of [base, shoulder, elbow, wrist, ee].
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
    """Analytical top-down IK for the Lime 6-DoF SARA arm (from Tutorial 13 ``mission.py``).

    Computes joint angles placing ``end_effector_link`` at ``(x, y, z)`` in
    ``base_footprint`` frame pointing straight down (``j2 + j3 + j5 = pi``), with
    gripper fingers aligned across ``object_yaw``. Returns ``None`` if unreachable.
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
    """Numerical 3x6 end-effector position Jacobian d(ee_pos)/dq via central differences."""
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
    """Damped Least Squares numerical IK (transferred from ``robot_control_mdps/``).

    Returns ``(q_sol, final_pos_error_m)``.
    """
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


# --- Smooth joint interpolation (prevents Tutorial 04's 47-deg nose-tipping) --

def cosine_blend(q_start: np.ndarray, q_end: np.ndarray, s: float) -> np.ndarray:
    """Smooth C1 cosine profile used in Lime Tutorial 04 (0 <= s <= 1)."""
    s = float(np.clip(s, 0.0, 1.0))
    alpha = 0.5 - 0.5 * math.cos(math.pi * s)
    return q_start + alpha * (q_end - q_start)


def quintic_blend(q_start: np.ndarray, q_end: np.ndarray, s: float) -> np.ndarray:
    """Smooth C2 minimum-jerk quintic polynomial (from ``robot_control_mdps/`` ex2)."""
    s = float(np.clip(s, 0.0, 1.0))
    alpha = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    return q_start + alpha * (q_end - q_start)
