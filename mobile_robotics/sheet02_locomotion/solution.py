"""Sheet 02, differential drive and control paradigms: our reference solution.

Tasks in our words (sheet02.pdf p1-2, private copy):
  Ex 1   A differential-drive robot must go from (1.0 m, 2.0 m, pi/2) to (1.5 m, 2.0 m, pi/2). One command is
         (v_l, v_r, t). (a) The smallest number of commands. (b) The shortest path length with that number.
         (c) The commands of the shortest path when any number of commands is allowed (wheel speed limit v,
         wheel distance l). (d) Its length.
  Ex 2   (a) Write diffdrive(x, y, theta, v_l, v_r, t, l): the pose after one command (forward kinematics).
         (b) Apply c1 = (0.3, 0.3, 3 s), c2 = (0.1, -0.1, 1 s), c3 = (0.2, 0, 2 s) from (1.5 m, 2.0 m, pi/2), l = 0.5 m.
  Extension (03-locomotion p5-6): Euler integration of the same motion, its error against the exact arc.
  Extension (02-paradigms p16-20): a potential-field controller, one start that passes and one that ends in a trap.

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from mobile_robotics import course  # noqa: E402

helpers = course.sibling(__file__, "helpers")


# --- Ex 2a: forward kinematics ------------------------------------------------------------------------

def diffdrive(x: float, y: float, theta: float, v_l: float, v_r: float, t: float, l: float):
    """Ex 2a: the pose (x_n, y_n, theta_n) after driving t seconds with wheel speeds v_l, v_r.

    Exact rotation about the ICC (03-locomotion p4-5), written in its chord form (README, Ex 2):
    the robot moves 2 R sin(dtheta / 2) along the heading theta + dtheta / 2. With R dtheta = v t,
    that chord is v t sin(dtheta / 2) / (dtheta / 2). The same line covers v_l == v_r (dtheta = 0: a straight line)
    and v_l == -v_r (v = 0: a turn on the spot), with no division by v_r - v_l.
    """
    v = 0.5 * (v_r + v_l)
    omega = (v_r - v_l) / l
    dtheta = omega * t
    chord = v * t * float(np.sinc(dtheta / (2.0 * math.pi)))   # np.sinc(z) = sin(pi z) / (pi z)
    mid = theta + 0.5 * dtheta
    return x + chord * math.cos(mid), y + chord * math.sin(mid), theta + dtheta


def apply_commands(pose, commands, l: float) -> np.ndarray:
    """Ex 2b: the start pose and the pose after each command, as an array of shape (k + 1, 3)."""
    poses = [tuple(float(p) for p in pose)]
    for v_l, v_r, t in commands:
        poses.append(diffdrive(*poses[-1], v_l, v_r, t, l))
    return np.array(poses)


# --- Ex 1: commands between two poses ------------------------------------------------------------------

def two_arc_commands(u: float, d: float = 0.5, v: float = 0.2, l: float = 0.5) -> list[tuple[float, float, float]]:
    """Ex 1a: two forward half circles. The first one moves the robot u metres to its right side.
    The second one moves it d - u metres more in the same direction. u outside [0, d] gives an overshoot.

    Half circle with chord c to the right of the robot: the ICC sits c/2 to the right, so R = -c/2 in the sign rule
    of 03-locomotion p4 (R > 0: ICC on the left). The outer wheel runs at the limit v: |omega| = v / (|R| + l/2).
    After the first half circle the robot faces the other way. So the second chord, seen from the robot, is -(d - u).
    """
    def half_turn(chord: float) -> tuple[float, float, float]:
        R = -0.5 * chord
        w = v / (abs(R) + 0.5 * l)
        w = -w if chord >= 0.0 else w                  # chord to the right: turn right (omega < 0)
        return w * (R - 0.5 * l), w * (R + 0.5 * l), math.pi / abs(w)

    return [half_turn(u), half_turn(-(d - u))]


def turn_drive_turn_commands(d: float = 0.5, v: float = 0.2, l: float = 0.5) -> list[tuple[float, float, float]]:
    """Ex 1c: turn right by pi/2 on the spot, drive d straight, turn left by pi/2 on the spot. Each wheel at speed v.

    On the spot |omega| = 2 v / l, so a quarter turn takes (pi/2) / (2 v / l) = pi l / (4 v).
    """
    t_turn = math.pi * l / (4.0 * v)
    return [(v, -v, t_turn), (v, v, d / v), (-v, v, t_turn)]


def path_length(commands) -> float:
    """Ex 1b, 1d: the distance that the robot centre travels: sum of |v_l + v_r| / 2 * t."""
    return float(sum(abs(0.5 * (v_l + v_r)) * t for v_l, v_r, t in commands))


# --- Extension (03-locomotion p5-6): Euler integration ----------------------------------------------------

def euler_diffdrive(x: float, y: float, theta: float, v_l: float, v_r: float, t: float, l: float, dt: float):
    """Extension: the same command with Euler steps: move along the current heading for dt, then turn.

    n = round(t / dt) steps of length t / n (at least one step).
    """
    v = 0.5 * (v_r + v_l)
    omega = (v_r - v_l) / l
    n = max(1, int(round(t / dt)))
    h = t / n
    for _ in range(n):
        x, y, theta = x + v * math.cos(theta) * h, y + v * math.sin(theta) * h, theta + omega * h
    return x, y, theta


# --- Extension (02-paradigms p16-20): potential field ------------------------------------------------------

def potential(p, goal, segments, k_att: float = 1.0, k_rep: float = 1.0, d0: float = 1.0) -> float:
    """Extension: U(p) = k_att |p - goal|^2 / 2 + sum over walls of k_rep (1/d - 1/d0)^2 / 2 for d < d0.

    d is the distance from p to the closest point of the wall (helpers.closest_point).
    """
    p = np.asarray(p, dtype=float)
    u = 0.5 * k_att * float(np.sum((p - np.asarray(goal, dtype=float)) ** 2))
    for seg in segments:
        _, d = helpers.closest_point(p, seg)
        if d < d0:
            u += 0.5 * k_rep * (1.0 / d - 1.0 / d0) ** 2
    return u


def force(p, goal, segments, k_att: float = 1.0, k_rep: float = 1.0, d0: float = 1.0) -> np.ndarray:
    """Extension: F = -grad U. Attraction -k_att (p - goal). Each wall within d0 pushes along (p - c) / d with
    the size k_rep (1/d - 1/d0) / d^2 (c: closest point of the wall)."""
    p = np.asarray(p, dtype=float)
    f = -k_att * (p - np.asarray(goal, dtype=float))
    for seg in segments:
        c, d = helpers.closest_point(p, seg)
        if d < d0:
            f = f + k_rep * (1.0 / d - 1.0 / d0) / d ** 2 * (p - c) / d
    return f


def follow_field(start, goal, segments, max_step: float = 0.05, gain: float = 0.05, max_steps: int = 5000,
                 tol: float = 0.05, k_att: float = 1.0, k_rep: float = 1.0, d0: float = 1.0):
    """Extension: move a point robot along F (02-paradigms p16). Return (path of shape (n, 2), reached).

    Each step has the length min(max_step, gain |F|) in the direction of F.
    Stop when the robot is closer than tol to the goal (reached), when |F| < 1e-6 (stuck), or after max_steps.
    """
    p = np.asarray(start, dtype=float)
    g = np.asarray(goal, dtype=float)
    path = [p.copy()]
    for _ in range(max_steps):
        if np.linalg.norm(p - g) < tol:
            break
        f = force(p, g, segments, k_att, k_rep, d0)
        size = float(np.linalg.norm(f))
        if size < 1e-6:
            break
        p = p + min(max_step, gain * size) * f / size
        path.append(p.copy())
    return np.array(path), bool(np.linalg.norm(p - g) < tol)
