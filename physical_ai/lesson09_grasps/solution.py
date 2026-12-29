"""Lesson 09, a grasp is a pose in the object frame: our solution (ours).

The same functions as exercise.py. NumPy only. Read README.md of this folder for the tasks.
Check (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --solution --lesson 09
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------- Ex 1: a grasp is a transform


def invert(t):
    """Ex 1: the inverse of a rigid transform (4 x 4): rotation R^T, translation -R^T p."""
    t = np.asarray(t, dtype=np.float64)
    out = np.eye(4)
    out[:3, :3] = t[:3, :3].T
    out[:3, 3] = -t[:3, :3].T @ t[:3, 3]
    return out


def grasp_in_base(t_world_base, t_world_obj, t_obj_grasp):
    """Ex 1: the tool frame of a grasp in the robot base frame: T_base_grasp = T_world_base^-1 T_world_obj T_obj_grasp."""
    return invert(t_world_base) @ np.asarray(t_world_obj, dtype=np.float64) @ np.asarray(t_obj_grasp, dtype=np.float64)


def pregrasp(t_base_grasp, back: float):
    """Ex 1: the pre-grasp: the grasp frame moved `back` metres against its own approach axis (its z axis)."""
    shift = np.eye(4)
    shift[2, 3] = -back
    return np.asarray(t_base_grasp, dtype=np.float64) @ shift


# ---------------------------------------------------------------- Ex 2: a 5-joint arm reaches only some poses


def approach_gap(t_base_tcp, pan_axis_xy) -> float:
    """Ex 2: the smallest approach error [degrees] that a 5-joint SO-101 must accept for this tool frame.

    The pan joint turns a vertical plane about the vertical pan axis. The other joints move the wrist-roll axis
    inside that plane, and the tool point lies on that axis. So the plane through the pan axis and the tool point
    must contain the approach axis a. The gap is asin(|a . n|), with n the horizontal normal of that plane.
    Returns 0.0 when the tool point is within 1 cm of the pan axis (the plane is free).
    """
    t = np.asarray(t_base_tcp, dtype=np.float64)
    r = t[:2, 3] - np.asarray(pan_axis_xy, dtype=np.float64)
    dist = float(np.hypot(*r))
    if dist < 0.01:
        return 0.0
    n = np.array([-r[1], r[0], 0.0]) / dist
    return math.degrees(math.asin(min(1.0, abs(float(t[:3, 2] @ n)))))


def pickable(t_world_base, t_world_obj, grasps, reach, pan_axis_xy, back: float = 0.05, max_gap: float = 3.0):
    """Ex 2: the index of the first grasp of the list that the arm can execute, or None.

    A grasp is executable if its pre-grasp and the grasp itself are both reached: reach(T_base_tcp)["ok"].
    Skip the inverse kinematics of a frame whose approach_gap exceeds max_gap: no joint vector can reach it.
    grasps is a list of 4 x 4 tool frames in the object frame.
    """
    for i, t_obj_grasp in enumerate(grasps):
        t_grasp = grasp_in_base(t_world_base, t_world_obj, t_obj_grasp)
        t_pre = pregrasp(t_grasp, back)
        if approach_gap(t_grasp, pan_axis_xy) > max_gap or approach_gap(t_pre, pan_axis_xy) > max_gap:
            continue
        if reach(t_pre)["ok"] and reach(t_grasp)["ok"]:
            return i
    return None


# ---------------------------------------------------------------- Ex 3: friction must carry the weight


def friction_limit(normal_forces, mu: float, g: float = 9.81) -> float:
    """Ex 3: the heaviest mass [kg] that jaws with these normal forces [N] can hold by friction: mu * sum(N) / g."""
    return float(mu * np.sum(np.asarray(normal_forces, dtype=np.float64)) / g)


def held(trial: dict, lift: float = 0.05, slip_tol: float = 0.002) -> bool:
    """Ex 3: the verdict of one hold trial: the box rose with the gripper (at least 90 % of the lift) and moved
    less than slip_tol [m] in the gripper during the hold."""
    return bool(trial["lift_m"] >= 0.9 * lift and trial["slip_m"] < slip_tol)


def heaviest(trial, lo: float, hi: float, tol: float = 0.005) -> float:
    """Ex 3: the heaviest held mass by bisection. trial(mass) -> bool; trial(lo) is True and trial(hi) is False.
    Returns the largest mass known to be held when hi - lo < tol."""
    if not trial(lo):
        raise ValueError("the lower mass is not held")
    if trial(hi):
        raise ValueError("the upper mass is held: raise it")
    while hi - lo >= tol:
        mid = 0.5 * (lo + hi)
        if trial(mid):
            lo = mid
        else:
            hi = mid
    return lo


# ---------------------------------------------------------------- Extension: move a body by force, not by its pose


def drag_force(x: float, v: float, target: float, k: float, c: float) -> float:
    """Extension: the force [N] of a spring-damper that pulls a body at position x [m] with speed v [m/s] towards
    target: k (target - x) - c v. The simulator then moves the body, and contacts can stop it."""
    return float(k * (target - x) - c * v)


def critical_damping(k: float, mass: float) -> float:
    """Extension: the damping [N s/m] at which a spring k [N/m] moves a mass [kg] to its target fastest without
    overshoot: 2 sqrt(k m)."""
    return float(2.0 * math.sqrt(k * mass))
