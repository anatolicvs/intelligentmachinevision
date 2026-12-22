"""Statistics of the soft-body evaluation stage (ours, NumPy and SciPy).

Intervals for one success rate, and the two sim-real agreement scores of the paper (Section IV-A):
MMRV (Mean Maximum Rank Variation, Li et al. 2024, SIMPLER, arXiv 2405.05941, Eq. 1) and the Pearson coefficient.
"""

from __future__ import annotations

import math

import numpy as np


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """95 % Wilson score interval of a binomial rate k / n. n = 0 gives [0, 1]."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float]:
    """Exact (Clopper-Pearson) interval from Beta quantiles; the paper reports this one."""
    from scipy.stats import beta

    if n == 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def mmrv(sim, real) -> float:
    """Mean Maximum Rank Variation: for each policy i, the largest real-rate gap |R_i - R_j| over the policies j
    that the simulator orders the other way round; then the mean over i. 0 means the simulator ranks like reality.
    """
    s, r = np.asarray(sim, dtype=float), np.asarray(real, dtype=float)
    n = s.size
    worst = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if (s[i] < s[j]) != (r[i] < r[j]):
                worst[i] = max(worst[i], abs(r[i] - r[j]))
    return float(worst.mean())


def pearson(sim, real) -> float:
    """Pearson correlation coefficient of two equal-length lists."""
    s, r = np.asarray(sim, dtype=float), np.asarray(real, dtype=float)
    s, r = s - s.mean(), r - r.mean()
    den = math.sqrt(float(s @ s) * float(r @ r))
    return float(s @ r / den) if den > 0 else float("nan")


def bootstrap_pearson(k_sim, n_sim, k_real, n_real, draws: int = 20000, seed: int = 0) -> list[float]:
    """95 % interval of the Pearson coefficient under binomial noise of every point (parametric bootstrap).

    Each draw resamples every success count from Binomial(n, k / n) in both domains. Draws with a constant
    list (no spread) are skipped.
    """
    rng = np.random.default_rng(seed)
    ks, ns = np.asarray(k_sim), np.asarray(n_sim)
    kr, nr = np.asarray(k_real), np.asarray(n_real)
    s = rng.binomial(ns, ks / ns, size=(draws, ks.size)) / ns
    r = rng.binomial(nr, kr / nr, size=(draws, kr.size)) / nr
    vals = [pearson(a, b) for a, b in zip(s, r) if a.std() > 0 and b.std() > 0]
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]
