"""Stage 2: the odometry motion model (L06 p11-16, p24; sheet 04 Ex 2; sheet 06 Ex 2a).

Plain words. Odometry reports each move as three parts: turn (rot1), drive straight (trans), turn (rot2).
The real move differs from the report. Each part gets a random error whose standard deviation grows
linearly with the size of the move (L06 p13):

    std(rot1)  = alpha1 |rot1| + alpha2 |trans|
    std(trans) = alpha3 |trans| + alpha4 (|rot1| + |rot2|)
    std(rot2)  = alpha1 |rot2| + alpha2 |trans|

Two forms of the same model:

    sample form    sample_motion_model_odometry   L06 p24: draw a new pose. A particle filter needs only this.
    density form   motion_model_odometry          L06 p16: p1 * p2 * p3 for a given pair (x, x').

Order of the three numbers. This module uses u = (rot1, trans, rot2), the order of the motion itself
and of the course data files (`ODOMETRY r1 t r2`). Sheet 04 and L06 p24 write u = <rot1, rot2, trans>.

Ours, not in the course: `motion_model_odometry` is a density over the three motion parameters.
As a density over the pose (x', y', theta') it needs the Jacobian 1 / trans_hat: see `pose_density`.
"""

from __future__ import annotations

import numpy as np

from fundamentals.mcl import sampling

ALPHA_SHEET04 = (0.1, 0.1, 0.01, 0.01)  # sheet 04 Ex 2c (the solution PDF uses 0.05, 0.05, 0.01, 0.01)
ALPHA_SHEET06 = (0.1, 0.1, 0.05, 0.05)  # sheet 06 Ex 2a, the particle-filter exercise


def wrap_angle(a):
    """Map angles to [-pi, pi)."""
    return (np.asarray(a, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def noise_std(u, alpha) -> np.ndarray:
    """Standard deviations of (rot1, trans, rot2) for the odometry reading u = (rot1, trans, rot2) (L06 p13)."""
    r1, t, r2 = (abs(float(v)) for v in u)
    a1, a2, a3, a4 = alpha
    return np.array([a1 * r1 + a2 * t, a3 * t + a4 * (r1 + r2), a1 * r2 + a2 * t])


def odometry_from_poses(x_prev, x_next) -> np.ndarray:
    """(rot1, trans, rot2) that moves x_prev to x_next (L06 p16 lines 2-4, or 5-7).

    Works on arrays of poses with shape (..., 3). For a pure rotation (trans = 0) we set rot1 = 0.
    """
    x_prev = np.asarray(x_prev, dtype=float)
    x_next = np.asarray(x_next, dtype=float)
    dx = x_next[..., 0] - x_prev[..., 0]
    dy = x_next[..., 1] - x_prev[..., 1]
    trans = np.hypot(dx, dy)
    rot1 = np.where(trans > 1e-12, wrap_angle(np.arctan2(dy, dx) - x_prev[..., 2]), 0.0)
    rot2 = wrap_angle(x_next[..., 2] - x_prev[..., 2] - rot1)
    return np.stack([rot1, trans, rot2], axis=-1)


def apply_odometry(poses, u) -> np.ndarray:
    """Move poses (N, 3) by motion parameters u: shape (3,) for all, or (N, 3) per pose (L06 p24 lines 5-7)."""
    poses = np.asarray(poses, dtype=float)
    u = np.broadcast_to(np.asarray(u, dtype=float), poses.shape)
    heading = poses[..., 2] + u[..., 0]
    out = np.empty_like(poses)
    out[..., 0] = poses[..., 0] + u[..., 1] * np.cos(heading)
    out[..., 1] = poses[..., 1] + u[..., 1] * np.sin(heading)
    out[..., 2] = wrap_angle(heading + u[..., 2])
    return out


def sample_motion_model_odometry(rng: np.random.Generator, poses, u, alpha=ALPHA_SHEET06,
                                 noise: str = "box_muller") -> np.ndarray:
    """L06 p24, vectorized over particles. poses (N, 3), u = (rot1, trans, rot2). Returns new poses (N, 3).

    `noise` chooses the sampler of stage 1: "box_muller", "twelve_uniforms", "rejection" or "triangular".
    """
    poses = np.atleast_2d(np.asarray(poses, dtype=float))
    n = poses.shape[0]
    std = noise_std(u, alpha)
    if noise == "triangular":
        eps = np.stack([sampling.sample_triangular(rng, 0.0, s, n) if s > 0 else np.zeros(n) for s in std], axis=1)
    else:
        sampler = sampling.SAMPLERS[noise]
        eps = sampler(rng, 0.0, 1.0, (n, 3)) * std
    return apply_odometry(poses, np.asarray(u, dtype=float) + eps)


def motion_model_odometry(x_next, u, x_prev, alpha=ALPHA_SHEET06) -> np.ndarray:
    """L06 p16: p(x' | x, u) = p1 * p2 * p3, with angle differences wrapped. x_next may be (M, 3).

    This is the density of the three motion parameters (rot1_hat, trans_hat, rot2_hat), as on the slide.
    """
    hat = odometry_from_poses(np.broadcast_to(np.asarray(x_prev, float), np.shape(x_next)), x_next)
    std = noise_std(u, alpha)
    p1 = sampling.prob_normal(wrap_angle(u[0] - hat[..., 0]), std[0])
    p2 = sampling.prob_normal(u[1] - hat[..., 1], std[1])
    p3 = sampling.prob_normal(wrap_angle(u[2] - hat[..., 2]), std[2])
    return p1 * p2 * p3


def pose_density(x_next, u, x_prev, alpha=ALPHA_SHEET06) -> np.ndarray:
    """Ours: the density over the pose (x', y', theta'). It is motion_model_odometry / trans_hat.

    Why: (x', y') are polar coordinates around (x, y) with radius trans_hat and angle theta + rot1_hat,
    so dx' dy' = trans_hat d(trans_hat) d(rot1_hat). theta' = theta + rot1_hat + rot2_hat adds d(rot2_hat).
    The slide density integrates to 1 over the motion parameters, not over the pose.
    """
    hat = odometry_from_poses(np.broadcast_to(np.asarray(x_prev, float), np.shape(x_next)), x_next)
    return motion_model_odometry(x_next, u, x_prev, alpha) / np.maximum(hat[..., 1], 1e-12)


# --- sheet 04 Ex 3: the circle of the velocity model (L06 p30), pen-and-paper results as code ---------

def velocity_circle_center(pose, v: float, w: float) -> np.ndarray:
    """Sheet 04 Ex 3a: center of the circle for constant (v, w): (x - v/w sin(theta), y + v/w cos(theta))."""
    x, y, th = pose
    return np.array([x - v / w * np.sin(th), y + v / w * np.cos(th)])


def velocity_move(pose, v: float, w: float, dt: float) -> np.ndarray:
    """Exact pose after dt on the circle (L06 p30): rotate about the center by w dt."""
    xc, yc = velocity_circle_center(pose, v, w)
    th = pose[2] + w * dt
    r = v / w
    return np.array([xc + r * np.sin(th), yc - r * np.cos(th), th])


def circle_center_from_poses(pose, pose_next) -> np.ndarray:
    """Sheet 04 Ex 3b-c: center = midpoint + mu (y - y', x' - x), with
    mu = 1/2 [(x - x') cos(theta) + (y - y') sin(theta)] / [(y - y') cos(theta) - (x - x') sin(theta)].
    The result uses only the two poses, not the velocities.
    """
    x, y, th = pose
    xn, yn = pose_next[0], pose_next[1]
    mu = 0.5 * ((x - xn) * np.cos(th) + (y - yn) * np.sin(th)) / ((y - yn) * np.cos(th) - (x - xn) * np.sin(th))
    return np.array([0.5 * (x + xn) + mu * (y - yn), 0.5 * (y + yn) + mu * (xn - x)])
