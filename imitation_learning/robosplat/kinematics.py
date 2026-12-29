"""Kinematics of the demonstration generator (ours): planar transforms, damped least-squares IK, min-jerk timing.

RoboSplat moves each key pose of the source demonstration with the object (generate_demo.py:77-81 at commit
372c9c7) and lets the mplib planner find joint paths (robot_util.py:307-337). Here the arm is the 5-DoF SO-101
in MuJoCo, so this file solves IK with our own damped least squares and joins key poses with min-jerk joint
interpolation. The IK holds the position exactly when it can and uses the 2-dimensional null space of the
position task for the orientation: a 5-DoF arm cannot reach every 6-DoF pose.
"""

from __future__ import annotations

import math

import numpy as np


# ---- rigid transforms ---------------------------------------------------------------------------------------------
def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def planar_pose(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rot_z(yaw)
    T[:3, 3] = (x, y, z)
    return T


def yaw_of(R: np.ndarray) -> float:
    """Yaw of a rotation matrix about world z (the heading of its x axis)."""
    return math.atan2(R[1, 0], R[0, 0])


def fold_yaw(yaw: float, reference: float, order: int) -> float:
    """The yaw equivalent to `yaw` under an `order`-fold symmetry about z that is nearest to `reference`.

    A cube looks the same after a 90 degree turn (order 4). RoboSplat folds with the 2-fold symmetry of a
    parallel gripper into [-pi/2, pi/2] (augment_util.py:14-21); with the cube the fold is [-pi/4, pi/4].
    """
    period = 2.0 * math.pi / order
    return reference + (yaw - reference + period / 2) % period - period / 2


def rotvec(R: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a rotation matrix (log map)."""
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = math.acos(cos)
    if ang < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if math.pi - ang < 1e-6:  # 180 degrees: take the axis from the symmetric part
        _, V = np.linalg.eigh((R + np.eye(3)) / 2.0)
        return V[:, -1] * ang
    return v * ang / (2.0 * math.sin(ang))


def min_jerk(n: int) -> np.ndarray:
    """n values from 0 (excluded) to 1 (included) on the min-jerk profile 10 s^3 - 15 s^4 + 6 s^5."""
    s = np.arange(1, n + 1) / n
    return 10 * s**3 - 15 * s**4 + 6 * s**5


# ---- IK ---------------------------------------------------------------------------------------------------------
def _dls_pinv(J: np.ndarray, damping: float) -> np.ndarray:
    return J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(J.shape[0]))


def solve_ik(m, d, site: int, qadr: np.ndarray, dadr: np.ndarray, target: np.ndarray, q0: np.ndarray,
             jnt_range: np.ndarray, iters: int = 300, damping: float = 1e-3, rot_weight: float = 1.0,
             tol: float = 1e-5) -> tuple[np.ndarray, float, float]:
    """Damped least-squares IK for the site pose `target` (4x4) over the joints at qadr/dadr.

    Primary task: position. Secondary task: orientation in the null space of the position Jacobian. The damped
    inverse makes this null space inexact near a stretched (singular) arm, so a position-only pass ends the solve
    when the position error is still above 0.1 mm.
    Returns (q, position error in m, orientation error in rad). `d` is a scratch MjData; it is changed.
    """
    q, ep, er = _solve(m, d, site, qadr, dadr, target, q0, jnt_range, iters, damping, rot_weight, tol)
    if ep > 1e-4 and rot_weight > 0:
        q, ep, er = _solve(m, d, site, qadr, dadr, target, q, jnt_range, iters, damping, 0.0, tol)
    return q, ep, er


def _solve(m, d, site, qadr, dadr, target, q0, jnt_range, iters, damping, rot_weight, tol):
    import mujoco
    q = np.asarray(q0, float).copy()
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    n = len(qadr)
    for _ in range(iters):
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p = d.site_xpos[site]
        R = d.site_xmat[site].reshape(3, 3)
        ep = target[:3, 3] - p
        er = rotvec(target[:3, :3] @ R.T)
        if np.linalg.norm(ep) < tol and (rot_weight == 0 or np.linalg.norm(er) < 1e-4):
            break
        mujoco.mj_jacSite(m, d, jacp, jacr, site)
        Jp, Jr = jacp[:, dadr], jacr[:, dadr]
        Jp_pinv = _dls_pinv(Jp, damping)
        null = np.eye(n) - Jp_pinv @ Jp
        dq = Jp_pinv @ ep
        if rot_weight > 0:
            dq = dq + null @ _dls_pinv(Jr @ null, damping * 10) @ (rot_weight * er - Jr @ dq)
        step = np.linalg.norm(dq)
        if step > 0.2:
            dq *= 0.2 / step
        q = np.clip(q + dq, jnt_range[:, 0], jnt_range[:, 1])
    d.qpos[qadr] = q
    mujoco.mj_kinematics(m, d)
    p = d.site_xpos[site]
    R = d.site_xmat[site].reshape(3, 3)
    return q, float(np.linalg.norm(target[:3, 3] - p)), float(np.linalg.norm(rotvec(target[:3, :3] @ R.T)))


def site_fk(m, d, site: int, qadr: np.ndarray, q: np.ndarray) -> np.ndarray:
    import mujoco
    d.qpos[qadr] = q
    mujoco.mj_kinematics(m, d)
    T = np.eye(4)
    T[:3, :3] = d.site_xmat[site].reshape(3, 3)
    T[:3, 3] = d.site_xpos[site]
    return T
