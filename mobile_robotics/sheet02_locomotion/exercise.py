"""Sheet 02, differential drive and control paradigms: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 02
Read README.md of this folder first. The functions match solution.py one to one.
A command is (v_l, v_r, t): wheel speeds in m/s and the driving time in s. Angles are in radians.
"""

from __future__ import annotations

import math  # noqa: F401
import pathlib
import sys

import numpy as np  # noqa: F401

_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from mobile_robotics import course  # noqa: E402

helpers = course.sibling(__file__, "helpers")


# --- Ex 2a: forward kinematics ------------------------------------------------------------------------

def diffdrive(x: float, y: float, theta: float, v_l: float, v_r: float, t: float, l: float):
    """Ex 2a: return (x_n, y_n, theta_n) after driving t seconds with the wheel speeds v_l and v_r.

    Use the exact rotation about the ICC (03-locomotion p4-5). Handle v_l == v_r (a straight line).
    Trap: do not test v_l == v_r with ==. A difference of 1e-13 must still give a correct pose (README, Ex 2).
    """
    raise NotImplementedError("sheet 02, Ex 2a: diffdrive, the pose after one command")


def apply_commands(pose, commands, l: float) -> np.ndarray:
    """Ex 2b: return the start pose and the pose after each command, as an array of shape (k + 1, 3)."""
    raise NotImplementedError("sheet 02, Ex 2b: apply a sequence of commands")


# --- Ex 1: commands between two poses ------------------------------------------------------------------

def two_arc_commands(u: float, d: float = 0.5, v: float = 0.2, l: float = 0.5) -> list[tuple[float, float, float]]:
    """Ex 1a: return two commands, each a forward half circle.

    The first half circle moves the robot u metres to its right side. The second moves it d - u metres more
    in the same direction and turns it back to the start heading. Put the outer wheel at the speed limit v.
    Trap: after the first half circle the robot faces the other way, so its right side is now the other side.
    """
    raise NotImplementedError("sheet 02, Ex 1a: two half circles from start to goal")


def turn_drive_turn_commands(d: float = 0.5, v: float = 0.2, l: float = 0.5) -> list[tuple[float, float, float]]:
    """Ex 1c: return three commands: turn right by pi/2 on the spot, drive d straight, turn left by pi/2.

    Each wheel runs at the speed limit v (forward or backward).
    """
    raise NotImplementedError("sheet 02, Ex 1c: turn, drive, turn")


def path_length(commands) -> float:
    """Ex 1b, 1d: return the distance that the robot centre travels during the commands."""
    raise NotImplementedError("sheet 02, Ex 1b/1d: length of the path of the robot centre")


# --- Extension (03-locomotion p5-6): Euler integration ----------------------------------------------------

def euler_diffdrive(x: float, y: float, theta: float, v_l: float, v_r: float, t: float, l: float, dt: float):
    """Extension: return the pose after the command with Euler steps.

    Use n = max(1, round(t / dt)) steps of length h = t / n. One step: move v h along the current heading,
    then add omega h to the heading.
    """
    raise NotImplementedError("sheet 02, extension: Euler integration of one command")


# --- Extension (02-paradigms p16-20): potential field ------------------------------------------------------

def potential(p, goal, segments, k_att: float = 1.0, k_rep: float = 1.0, d0: float = 1.0) -> float:
    """Extension: return U(p) = k_att |p - goal|^2 / 2 + sum over walls of k_rep (1/d - 1/d0)^2 / 2 for d < d0.

    d: distance from p to the wall. helpers.closest_point(p, segment) returns (closest point, distance).
    """
    raise NotImplementedError("sheet 02, extension: potential of goal and walls")


def force(p, goal, segments, k_att: float = 1.0, k_rep: float = 1.0, d0: float = 1.0) -> np.ndarray:
    """Extension: return F = -grad U as an array of shape (2,). A test compares it with finite differences of U."""
    raise NotImplementedError("sheet 02, extension: force = minus the gradient of the potential")


def follow_field(start, goal, segments, max_step: float = 0.05, gain: float = 0.05, max_steps: int = 5000,
                 tol: float = 0.05, k_att: float = 1.0, k_rep: float = 1.0, d0: float = 1.0):
    """Extension: move a point robot along the force. Return (path as an array (n, 2) with the start, reached).

    Step length min(max_step, gain |F|) in the direction of F. Stop when |p - goal| < tol (reached = True),
    when |F| < 1e-6 (stuck), or after max_steps.
    """
    raise NotImplementedError("sheet 02, extension: follow the potential field")
