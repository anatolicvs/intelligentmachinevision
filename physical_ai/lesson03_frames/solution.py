"""Lesson 03, conventions of rotations and frames: our reference solution (ours).

Same functions as exercise.py. NumPy only, so that every lesson environment can load it:
course.load("03", "solution"). Conventions of this file:
  quaternion  a NumPy array (w, x, y, z): the scalar first, as in OpenUSD (Gf.Quatd) and MuJoCo
  rotation    a 3 x 3 matrix that acts on column vectors: v_world = R @ v_local
  pose        a 4 x 4 matrix [[R, t], [0, 1]] that acts on column vectors
"""

from __future__ import annotations

import numpy as np

AXES = {"X": 0, "Y": 1, "Z": 2}


# ---------------------------------------------------------------- Ex 1: the order of the four components
def to_wxyz(q, order: str) -> np.ndarray:
    """Ex 1: four numbers in the order `order` ("wxyz" or "xyzw") -> (w, x, y, z). Works on (..., 4) arrays."""
    q = np.asarray(q, dtype=float)
    if order == "wxyz":
        return q.copy()
    if order == "xyzw":
        return q[..., [3, 0, 1, 2]]
    raise ValueError(f"order must be 'wxyz' or 'xyzw', not {order!r}")


def quat_mul(a, b) -> np.ndarray:
    """Ex 1: the Hamilton product a * b of (w, x, y, z) quaternions: b acts first, then a."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    w = aw * bw - np.sum(av * bv, axis=-1, keepdims=True)
    v = aw * bv + bw * av + np.cross(av, bv)
    return np.concatenate([w, v], axis=-1)


def quat_rotate(q, v) -> np.ndarray:
    """Ex 1: the vector v turned by the rotation of q (q is normalized first)."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, u = q[..., :1], q[..., 1:]
    v = np.asarray(v, dtype=float)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def angle_axis(q) -> tuple[float, np.ndarray]:
    """Ex 1: (angle in degrees in [0, 180], unit axis) of the rotation of q (q is normalized first)."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q                                           # q and -q are the same rotation
    s = np.linalg.norm(q[1:])
    angle = 2.0 * np.degrees(np.arctan2(s, q[0]))
    axis = q[1:] / s if s > 1e-15 else np.array([1.0, 0.0, 0.0])
    return float(angle), axis


# ---------------------------------------------------------------- Ex 2: the order of the three angles
def _axis_rotation(axis: str, deg: float) -> np.ndarray:
    """The 3 x 3 rotation about one axis "X", "Y" or "Z" by `deg` degrees (right hand)."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    i = AXES[axis]
    j, k = (i + 1) % 3, (i + 2) % 3
    r = np.eye(3)
    r[j, j], r[j, k], r[k, j], r[k, k] = c, -s, s, c
    return r


def euler_to_matrix(angles_deg, order: str) -> np.ndarray:
    """Ex 2: the rotation of a USD rotate op such as rotateXYZ: angles_deg = (about X, about Y, about Z); the
    first letter of `order` turns first, about the fixed axes of the parent."""
    r = np.eye(3)
    for axis in order:                                   # each later turn multiplies from the left
        r = _axis_rotation(axis, float(angles_deg[AXES[axis]])) @ r
    return r


def camera_axes(R) -> dict[str, np.ndarray]:
    """Ex 2: where a USD camera looks: its local -Z ("look"), +Y ("up") and +X ("right") in the parent frame."""
    R = np.asarray(R, dtype=float)
    return {"look": R @ np.array([0.0, 0.0, -1.0]), "up": R @ np.array([0.0, 1.0, 0.0]),
            "right": R @ np.array([1.0, 0.0, 0.0])}


# ---------------------------------------------------------------- Ex 3: the side of the multiplication
def pose(q, t) -> np.ndarray:
    """Ex 3: the 4 x 4 pose of a (w, x, y, z) quaternion (normalized first) and a translation."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                 [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                 [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = np.asarray(t, dtype=float)
    return T


def compose_local(T, D) -> np.ndarray:
    """Ex 3: the pose T moved by D, with D given in the own frame of T (tool frame, child frame)."""
    return np.asarray(T, dtype=float) @ np.asarray(D, dtype=float)


def compose_world(T, D) -> np.ndarray:
    """Ex 3: the pose T moved by D, with D given in the parent frame of T (world frame)."""
    return np.asarray(D, dtype=float) @ np.asarray(T, dtype=float)
