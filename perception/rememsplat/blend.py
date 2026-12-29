"""Alpha blending of many splats on one ray: why chunks disturb each other, and how to find the splats to repair."""

from __future__ import annotations

import math

import numpy as np

TAU = 0.01  # released threshold on the summed blend weight


def blend_weights(alpha: np.ndarray) -> np.ndarray:
    """w_i = alpha_i * product of (1 - alpha_j) of all splats in front. alpha (..., N), sorted from near to far."""
    a = np.asarray(alpha, float)
    front = np.concatenate([np.ones_like(a[..., :1]), np.cumprod(1 - a, -1)[..., :-1]], -1)
    return a * front


def composite(alpha: np.ndarray, value: np.ndarray) -> np.ndarray:
    """The value (colour or depth) that the ray shows. Both arrays (..., N), sorted from near to far."""
    return (blend_weights(alpha) * value).sum(-1)


def nearest_layer_error(k: int, steps: int = 20001) -> float:
    """Mean depth error of the nearest of k opaque layers, each with an independent normal error of size 1.

    The numeric integral of z * k * pdf(z) * (1 - cdf(z))^(k - 1). The value is negative: towards the camera."""
    z = np.linspace(-8, 8, steps)
    pdf = np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    tail = 0.5 * np.array([math.erfc(v / math.sqrt(2)) for v in z])
    f = z * k * pdf * tail ** (k - 1)
    return float(((f[1:] + f[:-1]) / 2).sum() * (z[1] - z[0]))


def repair_set(weights: np.ndarray, is_new: np.ndarray, tau: float = TAU) -> np.ndarray:
    """Which splats the refiner may change: all new ones, and old ones whose summed weight in the new views is above
    tau. weights (rays, N) is zero for a splat that a ray does not hit."""
    return is_new | (weights.sum(0) > tau)
