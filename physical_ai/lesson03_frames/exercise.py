"""Lesson 03, conventions of rotations and frames: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 03
Read README.md of this folder first. The functions match solution.py one to one.
Use NumPy only. SciPy, OpenUSD (pxr), MuJoCo and Isaac Lab are the oracles of the tests (lesson.toml, [forbid]).
Conventions of this file:
  quaternion  a NumPy array (w, x, y, z): the scalar first, as in OpenUSD (Gf.Quatd) and MuJoCo
  rotation    a 3 x 3 matrix that acts on column vectors: v_world = R @ v_local
  pose        a 4 x 4 matrix [[R, t], [0, 1]] that acts on column vectors
"""

from __future__ import annotations

import numpy as np

AXES = {"X": 0, "Y": 1, "Z": 2}


# ---------------------------------------------------------------- Ex 1: the order of the four components
def to_wxyz(q, order: str) -> np.ndarray:
    """Ex 1: four numbers in the order `order` -> a float array (w, x, y, z).

    order "wxyz": the scalar comes first (OpenUSD, MuJoCo). order "xyzw": the scalar comes last (Isaac Lab 3.0,
    SciPy by default, the fields of a ROS message). Work on arrays of shape (4,) and (n, 4). Raise ValueError
    for any other order.
    """
    raise NotImplementedError("lesson 03, Ex 1: to_wxyz")


def quat_mul(a, b) -> np.ndarray:
    """Ex 1: the Hamilton product a * b of two (w, x, y, z) quaternions: b turns first, then a.

    With a = (aw, av) and b = (bw, bv): w = aw*bw - av.bv and v = aw*bv + bw*av + av x bv.
    Work on arrays of shape (4,) and (n, 4).
    """
    raise NotImplementedError("lesson 03, Ex 1: quat_mul")


def quat_rotate(q, v) -> np.ndarray:
    """Ex 1: the vector v (shape (3,) or (n, 3)) turned by the rotation of q. Normalize q first."""
    raise NotImplementedError("lesson 03, Ex 1: quat_rotate")


def angle_axis(q) -> tuple[float, np.ndarray]:
    """Ex 1: (angle in degrees, unit axis) of the rotation of one quaternion q (shape (4,)). Normalize q first.

    q and -q are the same rotation: return the angle in [0, 180]. For angle 0 return the axis (1, 0, 0).
    """
    raise NotImplementedError("lesson 03, Ex 1: angle_axis")


# ---------------------------------------------------------------- Ex 2: the order of the three angles
def euler_to_matrix(angles_deg, order: str) -> np.ndarray:
    """Ex 2: the 3 x 3 rotation of a USD rotate op such as xformOp:rotateXYZ.

    angles_deg = (angle about X, angle about Y, angle about Z), in this order for every `order`.
    order is a string such as "XYZ" or "YXZ": the first letter turns first, about the fixed axes of the parent.
    So "XYZ" gives Rz @ Ry @ Rx. Write the three single-axis rotations yourself (right-hand rule).
    """
    raise NotImplementedError("lesson 03, Ex 2: euler_to_matrix")


def camera_axes(R) -> dict[str, np.ndarray]:
    """Ex 2: where a USD camera with rotation R looks. A USD camera looks along its local -Z, its image up is its
    local +Y and its image right is its local +X. Return {"look", "up", "right"} in the parent frame.
    """
    raise NotImplementedError("lesson 03, Ex 2: camera_axes")


# ---------------------------------------------------------------- Ex 3: the side of the multiplication
def pose(q, t) -> np.ndarray:
    """Ex 3: the 4 x 4 pose with the rotation of the (w, x, y, z) quaternion q (normalize it first) and the
    translation t."""
    raise NotImplementedError("lesson 03, Ex 3: pose")


def compose_local(T, D) -> np.ndarray:
    """Ex 3: the pose T moved by the pose D, where D is given in the own frame of T: the frame of the tool, the
    camera or the child prim."""
    raise NotImplementedError("lesson 03, Ex 3: compose_local")


def compose_world(T, D) -> np.ndarray:
    """Ex 3: the pose T moved by the pose D, where D is given in the parent frame of T (the world frame)."""
    raise NotImplementedError("lesson 03, Ex 3: compose_world")
