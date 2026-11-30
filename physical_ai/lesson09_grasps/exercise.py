"""Lesson 09, a grasp is a pose in the object frame: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 09
Read README.md of this folder first. The functions match solution.py one to one.
Use NumPy only. A transform is a 4 x 4 array: rotation in [:3, :3], translation in [:3, 3].
Do not use numpy.linalg.inv in invert: the tests use it as the oracle (lesson.toml, [forbid]).
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401

# ---------------------------------------------------------------- Ex 1: a grasp is a transform


def invert(t):
    """Ex 1: the inverse of a rigid transform (4 x 4): rotation R^T, translation -R^T p. Return a new array."""
    raise NotImplementedError("lesson 09, Ex 1: invert")


def grasp_in_base(t_world_base, t_world_obj, t_obj_grasp):
    """Ex 1: the tool frame of a grasp in the robot base frame.

    t_world_base  the robot base in the world      t_world_obj  the object in the world
    t_obj_grasp   the grasp: the tool frame in the object frame (what a grasp file stores)
    Chain the frames: world -> base is the inverse of base -> world.
    """
    raise NotImplementedError("lesson 09, Ex 1: grasp_in_base")


def pregrasp(t_base_grasp, back: float):
    """Ex 1: the pre-grasp: the grasp frame moved `back` metres against its own approach axis.

    The approach axis is the z axis of the tool frame (palm to finger tips). Move along the tool's z, not along
    the z of the world or the base. The orientation stays the same.
    """
    raise NotImplementedError("lesson 09, Ex 1: pregrasp")


# ---------------------------------------------------------------- Ex 2: a 5-joint arm reaches only some poses


def approach_gap(t_base_tcp, pan_axis_xy) -> float:
    """Ex 2: the smallest approach error [degrees] that a 5-joint SO-101 must accept for this tool frame.

    The pan joint turns a vertical plane about the vertical pan axis at pan_axis_xy (base frame). The other four
    joints keep the wrist-roll axis inside that plane, and the tool point lies on that axis. So the plane must hold
    the tool point; then the approach axis a (column 2 of the rotation) can only lie in that plane.
    Gap: asin(|a . n|) in degrees, with n the horizontal unit normal of the vertical plane through the pan axis and
    the tool point. Return 0.0 when the tool point is within 1 cm of the pan axis (any plane fits).
    """
    raise NotImplementedError("lesson 09, Ex 2: approach_gap")


def pickable(t_world_base, t_world_obj, grasps, reach, pan_axis_xy, back: float = 0.05, max_gap: float = 3.0):
    """Ex 2: the index of the first grasp of the list that the arm can execute, or None.

    grasps  a list of 4 x 4 tool frames in the object frame
    reach   reach(T_base_tcp) -> {"ok": bool, ...}: inverse kinematics (helpers.reach); it is slow
    A grasp is executable when both its pre-grasp (pregrasp(T, back)) and the grasp are reached.
    Do not call reach for a frame whose approach_gap exceeds max_gap: no joint vector can reach it.
    """
    raise NotImplementedError("lesson 09, Ex 2: pickable")


# ---------------------------------------------------------------- Ex 3: friction must carry the weight


def friction_limit(normal_forces, mu: float, g: float = 9.81) -> float:
    """Ex 3: the heaviest mass [kg] that jaws with these normal forces [N] can hold by friction alone.

    Each jaw contact can carry a tangential force up to mu times its normal force.
    """
    raise NotImplementedError("lesson 09, Ex 3: friction_limit")


def held(trial: dict, lift: float = 0.05, slip_tol: float = 0.002) -> bool:
    """Ex 3: the verdict of one hold trial (helpers.hold_trial): the box rose with the gripper by at least 90 % of
    `lift` (trial["lift_m"]) and moved less than slip_tol in the gripper during the hold (trial["slip_m"])."""
    raise NotImplementedError("lesson 09, Ex 3: held")


def heaviest(trial, lo: float, hi: float, tol: float = 0.005) -> float:
    """Ex 3: the heaviest held mass by bisection.

    trial(mass) -> bool. Raise ValueError if trial(lo) is False or trial(hi) is True.
    Halve [lo, hi] until hi - lo < tol; keep lo held and hi not held. Return lo.
    """
    raise NotImplementedError("lesson 09, Ex 3: heaviest")


# ---------------------------------------------------------------- Extension: move a body by force, not by its pose


def drag_force(x: float, v: float, target: float, k: float, c: float) -> float:
    """Extension: the force [N] of a spring-damper that pulls a body at position x [m] with speed v [m/s] towards
    target: k (target - x) - c v. The simulator then moves the body, and contacts can stop it."""
    raise NotImplementedError("lesson 09, extension: drag_force")


def critical_damping(k: float, mass: float) -> float:
    """Extension: the damping [N s/m] at which a spring k [N/m] moves a mass [kg] to its target fastest without
    overshoot: 2 sqrt(k m)."""
    raise NotImplementedError("lesson 09, extension: critical_damping")
