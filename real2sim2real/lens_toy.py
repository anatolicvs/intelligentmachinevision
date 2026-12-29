"""What a wide lens does to one 3D Gaussian, in NumPy. The picture behind 3DGUT and 3DGRT.

A splat is a set of 3D Gaussians. To rasterize one, a renderer needs its 2D covariance in the picture. Three ways:

    truth      send many points of the Gaussian through the lens, one by one (what tracing rays amounts to)
    straight   pretend that the lens is a straight line near the middle of the Gaussian (classic Gaussian splatting)
    7 points   send 7 chosen points through the real lens and fit an ellipse to them (3DGUT, arXiv 2412.12507)

The lens is an ideal fisheye: a point at angle a from the axis lands at the distance a from the picture middle.
"""
from __future__ import annotations

import numpy as np


def lens(p: np.ndarray) -> np.ndarray:
    """(N, 3) points in front of the camera to (N, 2) picture positions, in degrees from the middle."""
    r = np.linalg.norm(p[:, :2], axis=1)
    angle = np.degrees(np.arctan2(r, p[:, 2]))
    return p[:, :2] * np.where(r > 1e-12, angle / np.maximum(r, 1e-12), np.degrees(1) / p[:, 2])[:, None]


def gaussian(angle: float, size: float, thin: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of a Gaussian, 1 m away, `angle` degrees off the axis. With `thin` it stands upright like a broom handle."""
    a, thin = np.radians(angle), thin or size
    return np.array([np.sin(a), 0.0, np.cos(a)]), np.diag([thin, size, thin]) ** 2


def truth(middle, spread, n: int = 20000, seed: int = 0) -> np.ndarray:
    points = np.random.default_rng(seed).multivariate_normal(middle, spread, n)
    return lens(points[points[:, 2] > 0.02])


def straight(middle, spread) -> tuple[np.ndarray, np.ndarray]:
    """First-order rule (local affine approximation): the Jacobian of the lens at the mean, used for the whole Gaussian."""
    step = 1e-5
    J = np.stack([(lens((middle + step * e)[None])[0] - lens((middle - step * e)[None])[0]) / (2 * step) for e in np.eye(3)], 1)
    return lens(middle[None])[0], J @ spread @ J.T


def seven_points(middle, spread, alpha=1.0, beta=2.0, kappa=0.0) -> tuple[np.ndarray, np.ndarray]:
    """Unscented transform with the settings of 3DGUT."""
    lam = alpha**2 * (3 + kappa) - 3
    L = np.linalg.cholesky((3 + lam) * spread)
    p = lens(np.vstack([middle, middle + L.T, middle - L.T]))
    w = np.full(7, 1 / (2 * (3 + lam)))
    w_mean, w_cov = w.copy(), w.copy()
    w_mean[0] = lam / (3 + lam)
    w_cov[0] = w_mean[0] + 1 - alpha**2 + beta
    m = w_mean @ p
    return m, (p - m).T @ (w_cov[:, None] * (p - m))


def miss(angle: float, size: float, thin: float | None = None) -> dict:
    """How far the middle of the drawn ellipse sits from the true one, in degrees."""
    m, C = gaussian(angle, size, thin)
    t = truth(m, C, 200_000).mean(0)
    return {name: float(np.linalg.norm(f(m, C)[0] - t)) for name, f in (("straight", straight), ("7 points", seven_points))}
