"""Sheet 01, homogeneous transforms and a laser scan: our reference solution.

Tasks in our words (sheet01.pdf p1-2, private copy):
  Ex 1   A robot at pose x1 senses a landmark l in its own frame. (a) Express l in the global frame with T1.
         (b) Go back from the global frame to the frame of x1. (c) Find T12, the pose x2 seen from x1.
         (d) Express l in the frame of x2. The sheet gives symbols only; README.md uses our example numbers.
  Ex 2   A robot at (1.0 m, 0.5 m, pi/4) carries a laser at (0.2 m, 0 m, pi) in its own frame.
         (a) Plot the end points of the scan in the laser frame. (b) Find the odd property of the scan and explain it.
         (c) Compute and plot the robot centre, the laser centre and the end points in the world frame.
  Deck 04 (lecture extension, 04-sensors p9): the time of one full sonar scan.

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


# --- Ex 1: a landmark between two frames -----------------------------------------------------------

def se2(x: float, y: float, theta: float) -> np.ndarray:
    """Ex 1: the 3x3 homogeneous matrix T = [[R(theta), t], [0, 1]] of the pose (x, y, theta)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, x],
                     [s, c, y],
                     [0.0, 0.0, 1.0]])


def invert(T: np.ndarray) -> np.ndarray:
    """Ex 1b: T^-1 in closed form, [[R^T, -R^T t], [0, 1]]. R^T is the inverse of a rotation (01-transformations p2)."""
    R, t = T[:2, :2], T[:2, 2]
    out = np.eye(3)
    out[:2, :2] = R.T
    out[:2, 2] = -R.T @ t
    return out


def to_global(T1: np.ndarray, l) -> np.ndarray:
    """Ex 1a: ^g l = T1 [l; 1]. l has shape (2,) or (n, 2); the result has the same shape."""
    p = np.asarray(l, dtype=float)
    pts = np.atleast_2d(p)
    hom = np.c_[pts, np.ones(len(pts))]          # homogeneous coordinates, one row per point
    return (hom @ T1.T)[:, :2].reshape(p.shape)


def to_local(T1: np.ndarray, l_global) -> np.ndarray:
    """Ex 1b: ^x1 l = T1^-1 [^g l; 1]."""
    return to_global(invert(T1), l_global)


def relative(T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
    """Ex 1c: T12 = T1^-1 T2, the pose x2 in the frame of x1."""
    return invert(T1) @ T2


def landmark_in_frame2(T1: np.ndarray, T2: np.ndarray, l) -> np.ndarray:
    """Ex 1d: ^x2 l = T12^-1 [l; 1] = T2^-1 T1 [l; 1], with l given in the frame of x1."""
    return to_global(invert(relative(T1, T2)), l)


# --- Ex 2: the laser scan ---------------------------------------------------------------------------

def beam_angles(n: int, fov: float = math.pi) -> np.ndarray:
    """Ex 2a: n beam angles from -fov/2 to +fov/2, both ends included, equal steps (sheet01.pdf p2)."""
    return np.linspace(-fov / 2.0, fov / 2.0, n, endpoint=True)


def scan_to_points(ranges, angles) -> np.ndarray:
    """Ex 2a: the end points (n, 2) in the laser frame: (x, y) = r (cos a, sin a) (04-sensors p11)."""
    r = np.asarray(ranges, dtype=float)
    a = np.asarray(angles, dtype=float)
    return np.c_[r * np.cos(a), r * np.sin(a)]


def laser_in_world(robot_pose, mount) -> np.ndarray:
    """Ex 2c: T_world_laser = T_world_robot T_robot_laser (01-transformations p5-7: A B p)."""
    return se2(*robot_pose) @ se2(*mount)


def points_to_world(points_laser, robot_pose, mount) -> np.ndarray:
    """Ex 2c: the end points (n, 2) in the world frame."""
    return to_global(laser_in_world(robot_pose, mount), points_laser)


def see_through(ranges, angles, jump: float = 1.0, max_gap: float = 0.3) -> np.ndarray:
    """Ex 2b: mask of the beams that pass through a surface that their neighbours hit.

    Beam i is flagged if the nearest beam on each side that is shorter by more than `jump` exists,
    and the end points of these two shorter beams are closer than `max_gap`.
    Then beam i went through a hole narrower than max_gap in the surface that its neighbours hit.
    """
    r = np.asarray(ranges, dtype=float)
    pts = scan_to_points(r, angles)
    n = len(r)
    flags = np.zeros(n, dtype=bool)
    for i in range(n):
        j = i - 1
        while j >= 0 and not r[j] < r[i] - jump:
            j -= 1
        k = i + 1
        while k < n and not r[k] < r[i] - jump:
            k += 1
        if j >= 0 and k < n and np.linalg.norm(pts[j] - pts[k]) < max_gap:
            flags[i] = True
    return flags


# --- Deck 04 (lecture extension): sonar timing ---------------------------------------------------------

def sonar_scan_time(opening_deg: float = 15.0, max_range: float = 10.0,
                    speed: float = 330.0) -> tuple[int, float, float]:
    """04-sensors p9: sensors fired one after the other. Return (sensors for 360 deg, time per reading, time per scan).

    One reading waits for the echo from max_range: t = 2 max_range / speed (time of flight, 04-sensors p5).
    """
    n_sensors = math.ceil(360.0 / opening_deg - 1e-9)
    t_reading = 2.0 * max_range / speed
    return n_sensors, t_reading, n_sensors * t_reading
