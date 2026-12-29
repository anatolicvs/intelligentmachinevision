"""The two memories of ReMemSplat in NumPy, written from the formulas and checked against the released code.

Spatial memory: render the old map into the new views, find the patches that it does not explain, and start new tokens
only there. Token memory: give the decoder the old tokens that most new views can see.
The constants are the released values (upstream splatfactory/configs/rememsplat.yaml).
"""

from __future__ import annotations

import numpy as np

ERROR_LOW, ERROR_HIGH = 0.03, 0.1  # mean absolute RGB error of a patch: "explained" and "wrong"
PRIOR_SCALE, PRIOR_CENTRE = 10.0, 0.1
RATIO, MIN_TOKENS, CUT = 0.8, 16, 0.05
MAX_RETRIEVED = 2048


def patch_mean(x: np.ndarray, patch: int = 14) -> np.ndarray:
    """(V, H, W) pixels to (V, H / patch, W / patch) patch means."""
    v, h, w = x.shape
    return x.reshape(v, h // patch, patch, w // patch, patch).mean((2, 4))


def need(alpha: np.ndarray, error: np.ndarray) -> np.ndarray:
    """How much a patch needs new Gaussians, from 0 to 1: it is empty, or the old map shows the wrong colour."""
    return np.maximum(1 - alpha, np.clip((error - ERROR_LOW) / (ERROR_HIGH - ERROR_LOW), 0, 1))


def selection_score(need_: np.ndarray, learned: np.ndarray | float = 0.0) -> np.ndarray:
    """Weight of each patch in (0, 1). `learned` is the output of the trained network, 0 before the training."""
    return 1 / (1 + np.exp(-(learned + PRIOR_SCALE * (need_ - PRIOR_CENTRE))))


def token_budget(score: np.ndarray) -> int:
    """Number of new tokens: 0.8 times the sum of the weights, at least 16, at most one for each patch."""
    return int(min(score.size, max(MIN_TOKENS, round(RATIO * float(score.sum())))))


def weighted_kmeans(x: np.ndarray, weight: np.ndarray, start: np.ndarray, steps: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means in which each point pulls its centre with its weight.

    x (N, D) points, weight (N,), start (K,) indices of the first centres. Returns (centres (K, D), assignment (N,))."""
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    centre, old = x[start].copy(), None
    for _ in range(steps):
        assign = (x @ centre.T).argmax(1)  # largest cosine = smallest distance on the unit sphere
        if old is not None and (assign == old).all():
            break
        old = assign
        total = np.zeros_like(centre)
        np.add.at(total, assign, x * weight[:, None])
        mass = np.bincount(assign, weight, len(centre))
        keep = mass > 1e-6  # a centre without weight stays where it is
        centre[keep] = total[keep] / np.linalg.norm(total[keep], axis=1, keepdims=True)
    return centre, assign


def cluster_tokens(tokens: np.ndarray, weight: np.ndarray, assign: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean token and gate of each cluster. Clusters with a gate below 0.05 disappear.

    The gate is the weighted mean of the weights, sum(w^2) / sum(w), as in the released code. It scales the opacity of
    the 32 Gaussians of the token."""
    mass = np.bincount(assign, weight, k)
    gate = np.bincount(assign, weight**2, k) / np.maximum(mass, 1e-6)
    total = np.zeros((k, tokens.shape[1]))
    np.add.at(total, assign, tokens * weight[:, None])
    keep = gate > CUT
    return (total / np.maximum(mass, 1e-6)[:, None])[keep], gate[keep]


def views_that_see(points: np.ndarray, T_wc: np.ndarray, K: np.ndarray, side: int, near: float = 0.05) -> np.ndarray:
    """Number of views in which each world point (N, 3) falls inside the picture. K (3, 3) in pixels."""
    count = np.zeros(len(points), int)
    for T in T_wc:
        p = (points - T[:3, 3]) @ T[:3, :3]
        uv = p[:, :2] / np.maximum(p[:, 2:], 1e-6) * K[[0, 1], [0, 1]] + K[:2, 2]
        count += (p[:, 2] > near) & (uv >= 0).all(1) & (uv < side).all(1)
    return count


def retrieve(count: np.ndarray, rng: np.random.Generator, limit: int = MAX_RETRIEVED) -> np.ndarray:
    """Indices of the `limit` old tokens that most views see. Random numbers below 0.5 break the ties."""
    m = min(limit, int((count > 0).sum()))
    return np.argsort(-(count + 0.5 * rng.random(len(count))))[:m]
