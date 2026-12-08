"""Small geometry tools that more than one stage needs. NumPy only."""

from __future__ import annotations

import numpy as np


def quat_to_mat(q) -> np.ndarray:
    """Rotation matrix of a unit quaternion (w, x, y, z)."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotation_angle(r_a, r_b) -> float:
    """Angle of the rotation that turns r_a into r_b, in radians (the geodesic distance)."""
    cos = (np.trace(np.asarray(r_a).T @ np.asarray(r_b)) - 1.0) / 2.0
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


def rotation_vector(r) -> np.ndarray:
    """Axis times angle of a rotation matrix. Good for angles below pi."""
    angle = rotation_angle(np.eye(3), r)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    norm = np.linalg.norm(axis)
    return np.zeros(3) if norm < 1e-12 else axis / norm * angle


def kabsch(source, target, with_scale: bool = False):
    """The rigid motion (R, t) that best maps source points onto target points (least squares).

    With with_scale it also returns the scale s of the similarity target = s R source + t (Umeyama 1991).
    """
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    a, b = source - mu_s, target - mu_t
    u, sing, vt = np.linalg.svd(b.T @ a)
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rot = u @ d @ vt
    scale = float(np.trace(np.diag(sing) @ d) / np.sum(a * a)) if with_scale else 1.0
    trans = mu_t - scale * rot @ mu_s
    return (rot, trans, scale) if with_scale else (rot, trans)


def nearest_on_box(point, half):
    """The nearest point on the surface of a box, the inward normal there, and the distance.

    The box is centered at the origin of its own frame with half sizes `half`. The distance is negative
    for a point inside the box.
    """
    point, half = np.asarray(point, dtype=float), np.asarray(half, dtype=float)
    excess = np.abs(point) - half
    surface = np.clip(point, -half, half)
    if np.all(excess <= 0.0):  # inside: go to the nearest face
        axis = int(np.argmax(excess))
        surface = point.copy()
        surface[axis] = np.sign(point[axis] or 1.0) * half[axis]
        distance = float(excess[axis])
    else:
        axis = int(np.argmax(excess))
        distance = float(np.linalg.norm(point - surface))
    normal = np.zeros(3)
    normal[axis] = -np.sign(point[axis] or 1.0)
    return surface, normal, distance


# Six points fixed to the object, 5 cm from its center along each axis. Upstream measures the pose error of an
# object with such points (flash_chord/README.md, section 5: "MPPE").
POSE_KEYPOINTS = 0.05 * np.vstack((np.eye(3), -np.eye(3)))


def keypoint_error(pos_a, rot_a, pos_b, rot_b) -> float:
    """Mean distance between the six pose keypoints of two poses, in meters. One number for position and rotation."""
    a = POSE_KEYPOINTS @ np.asarray(rot_a).T + pos_a
    b = POSE_KEYPOINTS @ np.asarray(rot_b).T + pos_b
    return float(np.linalg.norm(a - b, axis=1).mean())
