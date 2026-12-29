"""Stage 4: the contact wrench fingerprint. What can a set of contacts do to the object?

A contact can push along its normal and, with friction, a little to the side. A push at a point also turns the
object. Force and torque together are a wrench, a vector with six numbers. The fingerprint of a set of contacts
is: for each of many directions in that six-dimensional space, how strong is the best single unit push?

The CHORD report calls the fingerprint the support function (equation 2) and builds a reward from it
(equation 3). This file follows the released code, flash_chord/objectives/wrench.py and contact.py. Where the
report and the code differ, both forms are here. NumPy only.

Shapes: points and normals are (C, 3) in the frame of the object. A normal points into the object. A normal
of length zero marks an empty contact slot. Directions are (K, 6). A fingerprint is (K,).
"""

from __future__ import annotations

import numpy as np

ACTIVE = 1e-3  # a support value above this counts as "there is a contact" (contact.py:14)
NUM_DIRECTIONS = 512  # upstream default (configs/objective/tracking.yaml)
NUM_EDGES = 8
FRICTION = 0.1
TOLERANCE = 0.1
VARIANCE = 0.1


def sample_directions(count: int = NUM_DIRECTIONS, radius: float = 1.0, seed: int = 0) -> np.ndarray:
    """Random unit directions in wrench space, (count, 6). The same recipe as upstream (wrench.py:21-27)."""
    basis = np.random.default_rng(seed).standard_normal((count, 6))
    basis[:, 3:] /= radius
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    return basis.astype(np.float32).astype(np.float64)  # upstream stores 32-bit numbers


def tangent_basis(normal: np.ndarray):
    """Two unit vectors that are normal to a unit vector and to each other (Frisvad 2012; wrench.py:37-75)."""
    nx, ny, nz = normal
    sign = 1.0 if nz >= 0.0 else -1.0
    a = -1.0 / (sign + nz)
    b = nx * ny * a
    t1 = np.array([1.0 + sign * nx * nx * a, sign * b, -sign * nx])
    t2 = np.array([b, sign + ny * ny * a, -ny])
    return t1 / np.linalg.norm(t1), t2 / np.linalg.norm(t2)


def cone_edges(normal, mu: float = FRICTION, edges: int = NUM_EDGES) -> np.ndarray:
    """Unit forces on the rim of the friction cone, plus the normal itself. Shape (edges + 1, 3)."""
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    t1, t2 = tangent_basis(normal)
    angles = np.linspace(0.0, 2.0 * np.pi, edges + 1)[:-1]
    rim = normal + mu * (np.cos(angles)[:, None] * t1 + np.sin(angles)[:, None] * t2)
    rim /= np.linalg.norm(rim, axis=1, keepdims=True)
    return np.vstack((rim, normal))


def wrench_matrix(points, normals, radius: float, mu: float = FRICTION, edges: int = NUM_EDGES) -> np.ndarray:
    """The wrench matrix W of equation 1: one column for each unit force of each contact. Shape (6, C*(edges+1)).

    A column is (f, p x f / radius). The division by the radius of the object gives force and torque the same
    unit. An empty slot gives columns of zeros.
    """
    points, normals = np.atleast_2d(points).astype(float), np.atleast_2d(normals).astype(float)
    columns = np.zeros((len(points), edges + 1, 6))
    for i, (p, n) in enumerate(zip(points, normals)):
        if np.linalg.norm(n) <= ACTIVE:
            continue
        forces = cone_edges(n, mu, edges)
        columns[i, :, :3] = forces
        columns[i, :, 3:] = np.cross(p, forces) / radius
    return columns.reshape(-1, 6).T


def support(directions, points, normals, radius: float, mu: float = FRICTION, edges: int = NUM_EDGES) -> np.ndarray:
    """The fingerprint: for each direction the largest projection of a column of W, never below zero. Shape (K,)."""
    w = wrench_matrix(points, normals, radius, mu, edges)
    if w.shape[1] == 0:
        return np.zeros(len(directions))
    return np.maximum((np.asarray(directions) @ w).max(axis=1), 0.0)


# ------------------------------------------------------------------------------------------------ rewards
#
# demo: fingerprint of the demonstration (what the report calls sigma_h). robot: fingerprint of the robot.


def cws_reward(demo, robot, tolerance: float = TOLERANCE, variance: float = VARIANCE) -> float:
    """The contact wrench reward as the released code computes it (contact.py:120-165), for one hand and one object.

    Each direction that the demonstration covers gives a score between 0 and 1. The reward is the mean score.
    A direction that the robot does not cover gives 0.
    """
    demo, robot = np.asarray(demo, dtype=float), np.asarray(robot, dtype=float)
    asked = demo > ACTIVE
    if not asked.any():
        return 0.0
    too_small = np.maximum((1.0 - tolerance) * demo - robot, 0.0)
    too_large = np.maximum(robot - (1.0 + tolerance) * demo, 0.0)
    score = np.exp(-(too_small**2 + too_large**2) / variance) * (robot > ACTIVE)
    return float(score[asked].sum() / asked.sum())


def cws_reward_report(demo, robot, tolerance: float = TOLERANCE, variance: float = VARIANCE) -> float:
    """The contact wrench reward as equation 3 of the report writes it: one exponential of the summed squares."""
    demo, robot = np.asarray(demo, dtype=float), np.asarray(robot, dtype=float)
    too_small = np.maximum((1.0 - tolerance) * demo - robot, 0.0)
    too_large = np.maximum(robot - (1.0 + tolerance) * demo, 0.0)
    return float(np.exp(-(np.sum(too_small**2) + np.sum(too_large**2)) / variance))


def missed_contact(demo, robot) -> float:
    """Share of the directions that the demonstration covers and the robot does not (contact.py:168-203)."""
    asked = np.asarray(demo) > ACTIVE
    return float(np.mean(np.asarray(robot)[asked] <= ACTIVE)) if asked.any() else 0.0


def unintended_contact(demo, robot) -> float:
    """Penalty for a robot contact where the demonstration has none (contact.py:206-243), one hand, one object."""
    demo, robot = np.asarray(demo), np.asarray(robot)
    if (demo > ACTIVE).any():
        return 0.0
    return float((robot > ACTIVE).any()) + float(np.mean(np.maximum(robot, 0.0) ** 2))


def force_closure(demo, robot, min_support: float = 0.01) -> float:
    """Share of all directions that the robot covers, where the demonstration has a contact (contact.py:246-282)."""
    if not (np.asarray(demo) > ACTIVE).any():
        return 0.0
    return float(np.mean(np.asarray(robot) > min_support))


def epsilon_sampled(fingerprint) -> float:
    """The smallest support over the sampled directions: an upper bound of the Ferrari-Canny number."""
    return float(np.min(fingerprint))


def epsilon_exact(points, normals, radius: float, mu: float = FRICTION, edges: int = NUM_EDGES) -> float:
    """The Ferrari-Canny number: the distance from the origin to the nearest face of the hull of the columns of W.

    Zero when the origin is not inside the hull: then one direction exists in which no contact can push.
    """
    from scipy.spatial import ConvexHull, QhullError

    w = wrench_matrix(points, normals, radius, mu, edges).T
    w = w[np.linalg.norm(w, axis=1) > 0.0]
    try:
        hull = ConvexHull(w)
    except (QhullError, ValueError):
        return 0.0
    return float(max(np.min(-hull.equations[:, -1]), 0.0))


def location_reward(demo_points, robot_points, scale: float = 0.02) -> float:
    """A reward that compares where the contacts are, not what they can do. Not from upstream: the lesson uses it
    as the contrast. Each demonstration contact looks for the nearest robot contact; the reward is a Gaussian of
    the mean distance.
    """
    demo_points, robot_points = np.atleast_2d(demo_points), np.atleast_2d(robot_points)
    if len(demo_points) == 0 or len(robot_points) == 0:
        return 0.0
    gaps = np.linalg.norm(demo_points[:, None] - robot_points[None], axis=-1).min(axis=1)
    return float(np.exp(-(gaps.mean() / scale) ** 2))
