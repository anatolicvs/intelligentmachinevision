"""Closed-loop control transferred from ``fundamentals/closed_loop/`` to TurtleBot3 Lime.

Reuses the exact repository implementations in ``fundamentals/closed_loop/``
(PID, differential flatness trajectory tracking, discrete-time LQR) and wraps
them for the TurtleBot3 Lime's velocity limits and 6-DoF SARA arm dynamics.
"""

from __future__ import annotations

import math
import sys
from typing import Optional, Sequence, Tuple

import numpy as np

from . import constants as C
from .kinematics import cosine_blend, quintic_blend, wrap_angle

if str(C.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(C.REPO_ROOT))

from fundamentals.closed_loop import flat_tracking as _flat  # noqa: E402
from fundamentals.closed_loop import lqr as _lqr  # noqa: E402
from fundamentals.closed_loop import pid as _pid  # noqa: E402


class LimeFlatnessTracker:
    """Differentially flat cubic trajectory tracker on TurtleBot3 Lime.

    Transfers ``fundamentals/closed_loop/flat_tracking.py`` (PoRA Example 3.1.2)
    directly to the TurtleBot3 Lime differential-drive base, integrating virtual
    acceleration into chassis ``(v_cmd, w_cmd)`` commands clamped to Lime limits.
    """

    def __init__(
        self,
        start_state: Tuple[float, float, float, float],
        end_state: Tuple[float, float, float, float],
        duration: float,
        kp: float = 2.0,
        kd: float = 2.5,
        v_max: float = C.MAX_LINEAR_SPEED,
        w_max: float = C.MAX_ANGULAR_SPEED,
    ):
        self.duration = float(duration)
        self.kp = float(kp)
        self.kd = float(kd)
        self.v_max = float(v_max)
        self.w_max = float(w_max)
        self.cx, self.cy = _flat.cubic_coefficients(start_state, end_state, self.duration)

    def reference(self, t: float) -> Tuple[float, float, float, float, float, float]:
        t_c = float(np.clip(t, 0.0, self.duration))
        return _flat.reference(self.cx, self.cy, t_c)

    def command(
        self,
        t: float,
        pose: np.ndarray,
        v_current: float,
        dt: float,
        closed_loop: bool = True,
    ) -> Tuple[float, float]:
        """Compute ``(v_cmd, w_cmd)`` at time ``t`` given pose ``[x, y, yaw]`` and speed."""
        t_c = float(np.clip(t, 0.0, self.duration))
        v_safe = max(float(v_current), 0.05)
        state = np.array([pose[0], pose[1], v_safe, pose[2]], dtype=np.float64)
        if closed_loop:
            a_cmd, w_cmd = _flat.tracking_control(self.cx, self.cy, t_c, state, kp=self.kp, kd=self.kd)
        else:
            a_cmd, w_cmd = _flat.open_loop_control(self.cx, self.cy, t_c)
        v_cmd = float(np.clip(v_safe + a_cmd * dt, -self.v_max, self.v_max))
        w_cmd = float(np.clip(w_cmd, -self.w_max, self.w_max))
        return v_cmd, w_cmd


class LimeUnicycleLQR:
    """Discrete-time LQR lateral/heading trajectory tracker using ``fundamentals/closed_loop/lqr.py``.

    Linearizes the unicycle tracking error ``e = [e_along, e_cross, e_yaw]^T``
    around nominal forward speed ``v_nom`` and solves the discrete-time Riccati
    recursion ``lqr_discrete_infinite`` (PoRA Section 3.2) for optimal gain ``K``.
    """

    def __init__(
        self,
        v_nom: float = 0.20,
        dt: float = 1.0 / 60.0,
        q_diag: Sequence[float] = (10.0, 25.0, 8.0),
        r_diag: Sequence[float] = (1.0, 0.5),
    ):
        self.v_nom = float(v_nom)
        self.dt = float(dt)
        # Error dynamics in robot frame:
        #   e_x_{k+1}     = e_x_k + dt * dv
        #   e_y_{k+1}     = e_y_k + dt * v_nom * e_theta_k
        #   e_theta_{k+1} = e_theta_k + dt * dw
        A = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, self.v_nom * self.dt],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        B = np.array(
            [
                [self.dt, 0.0],
                [0.0, 0.0],
                [0.0, self.dt],
            ],
            dtype=np.float64,
        )
        Q = np.diag(np.asarray(q_diag, dtype=np.float64))
        R = np.diag(np.asarray(r_diag, dtype=np.float64))
        self.K, self.P, self.riccati_steps = _lqr.lqr_discrete_infinite(A, B, Q, R, tol=1e-7)
        self.closed_loop_eigs = np.linalg.eigvals(A - B @ self.K)

    def command(
        self,
        pose: np.ndarray,
        ref_pose: np.ndarray,
        ref_v: float,
        ref_w: float,
    ) -> Tuple[float, float]:
        """Compute LQR feedback ``(v_cmd, w_cmd)`` to track ``(ref_pose, ref_v, ref_w)``."""
        dx = float(pose[0] - ref_pose[0])
        dy = float(pose[1] - ref_pose[1])
        c, s = math.cos(float(ref_pose[2])), math.sin(float(ref_pose[2]))
        e_along = c * dx + s * dy
        e_cross = -s * dx + c * dy
        e_yaw = float(wrap_angle(pose[2] - ref_pose[2]))
        e = np.array([e_along, e_cross, e_yaw], dtype=np.float64)
        du = -self.K @ e
        v_cmd = float(np.clip(ref_v + du[0], -C.MAX_LINEAR_SPEED, C.MAX_LINEAR_SPEED))
        w_cmd = float(np.clip(ref_w + du[1], -C.MAX_ANGULAR_SPEED, C.MAX_ANGULAR_SPEED))
        return v_cmd, w_cmd


def waypoint_drive_command(
    pose: np.ndarray,
    goal_xy: Sequence[float],
    v_max: float = 0.22,
    w_max: float = 0.60,
) -> Tuple[float, float]:
    """Turn-then-drive waypoint follower matching Lime Tutorial 14 ``14_slam.py``."""
    dx = float(goal_xy[0] - pose[0])
    dy = float(goal_xy[1] - pose[1])
    dist = math.hypot(dx, dy)
    err = float(wrap_angle(math.atan2(dy, dx) - pose[2]))
    w = float(np.clip(1.6 * err, -w_max, w_max))
    v = 0.0 if abs(err) > 0.35 else float(min(v_max, 0.7 * dist + 0.04))
    return v, w


class SmoothArmInterpolator:
    """Smooth cosine or quintic joint-space interpolator (prevents Tutorial 04 base tipping)."""

    def __init__(self, q_start: np.ndarray, q_end: np.ndarray, duration: float = 1.5, mode: str = "cosine"):
        self.q_start = np.asarray(q_start, dtype=np.float64).copy()
        self.q_end = np.asarray(q_end, dtype=np.float64).copy()
        self.duration = max(float(duration), 1e-3)
        self.mode = mode

    def target_at(self, elapsed_s: float) -> np.ndarray:
        s = float(np.clip(elapsed_s / self.duration, 0.0, 1.0))
        if self.mode == "quintic":
            return quintic_blend(self.q_start, self.q_end, s)
        return cosine_blend(self.q_start, self.q_end, s)


class JointPIDBank:
    """Per-joint PID bank reusing ``fundamentals/closed_loop/pid.py``."""

    def __init__(self, n_joints: int, kp: float, ki: float, kd: float, dt: float):
        self.controllers = [_pid.PID(kp, ki, kd, dt) for _ in range(n_joints)]

    def reset(self) -> None:
        for c in self.controllers:
            c.reset()

    def step(self, ref: np.ndarray, meas: np.ndarray) -> np.ndarray:
        return np.array([c.step(float(r), float(m)) for c, r, m in zip(self.controllers, ref, meas)], dtype=np.float64)
