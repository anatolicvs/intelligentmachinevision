"""Joint control, inverse kinematics and the scripted pick-and-place expert.

  - quintic time scaling and a PID controller (exercises: ``robot_control_mdps/exercises/ex2.py``)
  - damped least squares IK for the TCP position and the approach axis (exercise: ``ex1.py`` in the same folder)
  - ``TargetIntegrator`` and ``ScriptedPickPlaceExpert``: NumPy versions of ``TargetIntegrator`` and ``ScriptedExpert``
    in ``urdf2vla/sim/teleop.py``, with other step sizes and waiting times
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


def quintic_time_scaling(s: float | np.ndarray) -> float | np.ndarray:
    """Minimum-jerk profile between two rest positions: ``10 s^3 - 15 s^4 + 6 s^5``, with s clipped to [0, 1]."""
    s_clip = np.clip(s, 0.0, 1.0)
    return 10.0 * s_clip**3 - 15.0 * s_clip**4 + 6.0 * s_clip**5


def generate_quintic_waypoints(start: np.ndarray, end: np.ndarray, num_points: int) -> np.ndarray:
    """Return ``num_points`` rows from start to end. Velocity and acceleration are zero at both ends."""
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    s = np.linspace(0.0, 1.0, max(int(num_points), 2))
    alpha = quintic_time_scaling(s)[:, None]
    return start[None, :] + alpha * (end - start)[None, :]


class JointPIDController:
    """PID controller for all joints. It limits the integral term and, if limits are given, the torque."""

    def __init__(
        self,
        n_joints: int,
        kp: float = 150.0,
        ki: float = 10.0,
        kd: float = 14.0,
        effort_limits: Optional[np.ndarray] = None,
        integral_limit: float = 2.0,
    ):
        self.n_joints = n_joints
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.effort_limits = None if effort_limits is None else np.asarray(effort_limits, dtype=np.float64)
        self.integral_limit = float(integral_limit)
        self.reset()

    def reset(self) -> None:
        self._integral = np.zeros(self.n_joints, dtype=np.float64)
        self._prev_err: Optional[np.ndarray] = None

    def compute(self, q_target: np.ndarray, q_curr: np.ndarray, dt: float) -> np.ndarray:
        err = np.asarray(q_target, dtype=np.float64) - np.asarray(q_curr, dtype=np.float64)
        self._integral = np.clip(self._integral + err * dt, -self.integral_limit, self.integral_limit)
        d_err = np.zeros_like(err) if self._prev_err is None else (err - self._prev_err) / max(dt, 1e-6)
        self._prev_err = err.copy()
        tau = self.kp * err + self.ki * self._integral + self.kd * d_err
        if self.effort_limits is not None:
            tau = np.clip(tau, -self.effort_limits, self.effort_limits)
        return tau


def damped_least_squares_ik(
    fk_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    q_init: np.ndarray,
    target_pos: np.ndarray,
    target_approach: np.ndarray = np.array([0.0, 0.0, -1.0]),
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
    damping: float = 0.04,
    rot_weight: float = 0.25,
    max_iters: int = 120,
    pos_tol: float = 1.5e-3,
    ang_tol_rad: float = math.radians(2.5),
    step_clip: float = 0.35,
) -> Tuple[np.ndarray, float, float, bool]:
    """Find joint angles for a TCP position and a direction of the approach axis.

    The rotation about the approach axis stays free. Each iteration takes the step
    ``dq = J^T (J J^T + damping^2 I)^-1 e`` with a numerical Jacobian J and keeps the joints inside their limits.
    ``ReachChecker`` in ``urdf2vla/urdf/reach.py`` uses the same method with other tolerances and several start poses.

    Return the joint angles, the position error [m], the angle error [rad] and True if both errors are small enough.
    """
    q = np.asarray(q_init, dtype=np.float64).copy()
    target_pos = np.asarray(target_pos, dtype=np.float64)
    target_app = np.asarray(target_approach, dtype=np.float64)
    target_app = target_app / max(float(np.linalg.norm(target_app)), 1e-9)
    n = len(q)
    lo = np.full(n, -math.pi) if lower is None else np.asarray(lower, dtype=np.float64)
    hi = np.full(n, math.pi) if upper is None else np.asarray(upper, dtype=np.float64)
    q = np.clip(q, lo, hi)

    eps = 1e-5
    eye6 = np.eye(6, dtype=np.float64)
    pos_err = float("inf")
    ang_err = float("inf")

    for _ in range(max_iters):
        p, app = fk_fn(q)
        app = app / max(float(np.linalg.norm(app)), 1e-9)
        dp = target_pos - p
        da = target_app - app
        pos_err = float(np.linalg.norm(dp))
        cos_a = float(np.clip(np.dot(app, target_app), -1.0, 1.0))
        ang_err = math.acos(cos_a)
        if pos_err < pos_tol and ang_err < ang_tol_rad:
            return q, pos_err, ang_err, True

        res = np.concatenate([dp, rot_weight * da])
        J = np.zeros((6, n), dtype=np.float64)
        for k in range(n):
            dq = np.zeros(n, dtype=np.float64)
            dq[k] = eps
            p2, a2 = fk_fn(q + dq)
            a2 = a2 / max(float(np.linalg.norm(a2)), 1e-9)
            J[:3, k] = (p2 - p) / eps
            J[3:, k] = rot_weight * (a2 - app) / eps

        x = np.linalg.solve(J @ J.T + (damping**2) * eye6, res)
        step = np.clip(J.T @ x, -step_clip, step_clip)
        q = np.clip(q + step, lo, hi)

    p, app = fk_fn(q)
    app = app / max(float(np.linalg.norm(app)), 1e-9)
    pos_err = float(np.linalg.norm(target_pos - p))
    ang_err = math.acos(float(np.clip(np.dot(app, target_app), -1.0, 1.0)))
    return q, pos_err, ang_err, bool(pos_err < pos_tol and ang_err < ang_tol_rad)


@dataclass
class TeleopSpec:
    """Step sizes, tolerances and waiting times of the expert.

    ``urdf2vla/schema/teleop.py`` has similar fields. Its steps are smaller (0.008 m) and its waits longer (20 steps
    for the gripper).
    """

    max_step_m: float = 0.018        # largest move of the TCP goal in one control step (20 Hz)
    max_lead_m: float = 0.040        # largest distance between the goal and the TCP
    approach_height_m: float = 0.12  # stop height above the object and above the release point
    place_height_offset_m: float = 0.015
    waypoint_tol_precise_m: float = 0.008  # for the moves to the object and to the bin (phases 0, 1, 4, 5)
    waypoint_tol_coarse_m: float = 0.020
    gripper_wait_steps: int = 8
    success_hold_steps: int = 8


class TargetIntegrator:
    """Move the TCP goal toward a waypoint in limited steps, never more than ``max_lead_m`` ahead of the TCP."""

    def __init__(self, spec: TeleopSpec):
        self.spec = spec
        self.goal_pos = np.zeros(3, dtype=np.float64)

    def reset(self, tcp_pos: np.ndarray) -> None:
        self.goal_pos = np.asarray(tcp_pos, dtype=np.float64).copy()

    def step_toward(self, desired_pos: np.ndarray, actual_tcp_pos: np.ndarray) -> np.ndarray:
        desired = np.asarray(desired_pos, dtype=np.float64)
        actual = np.asarray(actual_tcp_pos, dtype=np.float64)
        dp = desired - self.goal_pos
        dist = float(np.linalg.norm(dp))
        if dist > self.spec.max_step_m:
            dp = dp / dist * self.spec.max_step_m
        self.goal_pos = self.goal_pos + dp

        # If something blocks the arm, the goal must not run away from it
        lead = self.goal_pos - actual
        lead_norm = float(np.linalg.norm(lead))
        if lead_norm > self.spec.max_lead_m:
            self.goal_pos = actual + lead / lead_norm * self.spec.max_lead_m
        return self.goal_pos.copy()


class ScriptedPickPlaceExpert:
    """Pick-and-place expert with the eight phases of ``ScriptedExpert`` in ``urdf2vla/sim/teleop.py``.

    It reads the object position from the simulator. ``PHASE_NAMES`` lists the phases:
      0, 1: go above the object, then down to it
      2: close the gripper; from here the grasp position is fixed, because the held object moves with the hand
      3, 4: lift, then go above the bin
      5: go down until the object is ``place_height_offset_m`` above the rim of the bin
      6, 7: open the gripper, then go up
    """

    PHASE_NAMES = (
        "above_object",
        "descend_grasp",
        "close_gripper",
        "lift_object",
        "above_bin",
        "descend_place",
        "open_gripper",
        "retreat_above_bin",
    )

    def __init__(self, spec: Optional[TeleopSpec] = None):
        self.spec = spec or TeleopSpec()
        self.integrator = TargetIntegrator(self.spec)
        self.phase: int = 0
        self.wait: int = 0
        self.gripper_open: bool = True
        self.grasp_latched: Optional[np.ndarray] = None
        self.obj_half_z: float = 0.025

    def reset(self, tcp_pos: np.ndarray, obj_size_z: float) -> None:
        self.integrator.reset(tcp_pos)
        self.phase = 0
        self.wait = 0
        self.gripper_open = True
        self.grasp_latched = None
        self.obj_half_z = 0.5 * float(obj_size_z)

    def step(
        self,
        tcp_pos: np.ndarray,
        obj_pos: np.ndarray,
        bin_pos: np.ndarray,
        bin_rim_z: float,
    ) -> Tuple[np.ndarray, float, bool]:
        """Return the next TCP goal, the gripper command (0 closed, 1 open) and True after the last phase."""
        s = self.spec
        obj = np.asarray(obj_pos, dtype=np.float64)
        grasp = obj.copy()
        if self.phase >= 2:
            if self.grasp_latched is None:
                self.grasp_latched = grasp.copy()
            grasp = self.grasp_latched

        place = np.array(
            [bin_pos[0], bin_pos[1], bin_rim_z + self.obj_half_z + s.place_height_offset_m],
            dtype=np.float64,
        )
        up = np.array([0.0, 0.0, s.approach_height_m], dtype=np.float64)

        plan: List[Tuple[str, Optional[np.ndarray]]] = [
            ("move", grasp + up),
            ("move", grasp),
            ("close", None),
            ("move", grasp + up),
            ("move", place + up),
            ("move", place),
            ("open", None),
            ("move", place + up),
        ]

        done = False
        target = self.integrator.goal_pos.copy()
        if self.phase >= len(plan):
            done = True
        else:
            kind, wp = plan[self.phase]
            if kind in ("close", "open"):
                self.gripper_open = kind == "open"
                self.wait += 1
                if self.wait >= s.gripper_wait_steps:
                    self.wait = 0
                    self.phase += 1
            else:
                assert wp is not None
                target = wp
                tol = s.waypoint_tol_precise_m if self.phase in (0, 1, 4, 5) else s.waypoint_tol_coarse_m
                if float(np.linalg.norm(wp - tcp_pos)) < tol:
                    self.phase += 1

        smoothed_goal = self.integrator.step_toward(target, tcp_pos)
        return smoothed_goal, (1.0 if self.gripper_open else 0.0), done
