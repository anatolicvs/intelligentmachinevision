"""Sheet 01, homogeneous transforms and a laser scan: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 01
Read README.md of this folder first. The functions match solution.py one to one.
Angles are in radians. A pose is (x, y, theta). A homogeneous matrix is a 3x3 NumPy array.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np  # noqa: F401

_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from mobile_robotics import course  # noqa: E402

helpers = course.sibling(__file__, "helpers")


# --- Ex 1: a landmark between two frames -----------------------------------------------------------

def se2(x: float, y: float, theta: float) -> np.ndarray:
    """Ex 1: return the 3x3 matrix [[cos -sin x], [sin cos y], [0 0 1]] of the pose (x, y, theta)."""
    raise NotImplementedError("sheet 01, Ex 1: homogeneous matrix of a pose")


def invert(T: np.ndarray) -> np.ndarray:
    """Ex 1b: return T^-1 in closed form: [[R^T, -R^T t], [0, 1]]. Do not call np.linalg.inv."""
    raise NotImplementedError("sheet 01, Ex 1b: closed-form inverse of a homogeneous matrix")


def to_global(T1: np.ndarray, l) -> np.ndarray:
    """Ex 1a: return T1 [l; 1] without the last 1. l has shape (2,) or (n, 2); keep that shape in the result."""
    raise NotImplementedError("sheet 01, Ex 1a: landmark from the robot frame to the global frame")


def to_local(T1: np.ndarray, l_global) -> np.ndarray:
    """Ex 1b: return T1^-1 [l_global; 1] without the last 1 (same shapes as to_global)."""
    raise NotImplementedError("sheet 01, Ex 1b: landmark from the global frame to the robot frame")


def relative(T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
    """Ex 1c: return T12, the pose x2 seen from x1. Hint of the sheet: a product of two matrices."""
    raise NotImplementedError("sheet 01, Ex 1c: T12 = T1^-1 T2")


def landmark_in_frame2(T1: np.ndarray, T2: np.ndarray, l) -> np.ndarray:
    """Ex 1d: l is given in the frame of x1. Return it in the frame of x2."""
    raise NotImplementedError("sheet 01, Ex 1d: landmark in the frame of x2")


# --- Ex 2: the laser scan ---------------------------------------------------------------------------

def beam_angles(n: int, fov: float = math.pi) -> np.ndarray:
    """Ex 2a: return n angles from -fov/2 to +fov/2, both ends included, in equal steps.

    Trap: np.linspace takes endpoint=True (a bool). The string 'false' would also count as True.
    """
    raise NotImplementedError("sheet 01, Ex 2a: beam angles of the scan")


def scan_to_points(ranges, angles) -> np.ndarray:
    """Ex 2a: return the end points, shape (n, 2), in the laser frame: (x, y) = r (cos a, sin a)."""
    raise NotImplementedError("sheet 01, Ex 2a: end points in the laser frame")


def laser_in_world(robot_pose, mount) -> np.ndarray:
    """Ex 2c: return T_world_laser, the 3x3 pose of the laser in the world frame.

    robot_pose: the robot in the world. mount: the laser in the robot frame. Trap: the order of the product.
    """
    raise NotImplementedError("sheet 01, Ex 2c: pose of the laser in the world frame")


def points_to_world(points_laser, robot_pose, mount) -> np.ndarray:
    """Ex 2c: return the end points (n, 2) in the world frame. Use laser_in_world and to_global."""
    raise NotImplementedError("sheet 01, Ex 2c: end points in the world frame")


def see_through(ranges, angles, jump: float = 1.0, max_gap: float = 0.3) -> np.ndarray:
    """Ex 2b: return a bool mask (n,) of the beams that pass through a surface that their neighbours hit.

    Rule: for beam i, search to the left for the nearest beam j with r[j] < r[i] - jump,
    and to the right for the nearest beam k with r[k] < r[i] - jump.
    Flag beam i if both exist and the end points of j and k are closer than max_gap.
    """
    raise NotImplementedError("sheet 01, Ex 2b: find the beams that see through a surface")


# --- Deck 04 (lecture extension): sonar timing ---------------------------------------------------------

def sonar_scan_time(opening_deg: float = 15.0, max_range: float = 10.0,
                    speed: float = 330.0) -> tuple[int, float, float]:
    """04-sensors p9: return (sensors for 360 deg, time per reading [s], time per full scan [s]).

    The sensors fire one after the other. One reading waits for the echo from max_range and back.
    """
    raise NotImplementedError("sheet 01, deck 04: time of one sonar scan")
