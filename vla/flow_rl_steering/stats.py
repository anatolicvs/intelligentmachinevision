# SPDX-License-Identifier: Apache-2.0
"""95 % intervals for success rates.

Wilson score interval (Wilson 1927) for one policy evaluated on n episodes with k successes:
    p = k / n,  center = (p + z^2 / 2n) / (1 + z^2 / n),  half = z sqrt(p (1 - p) / n + z^2 / 4n^2) / (1 + z^2 / n)
Percentile bootstrap (Efron 1979) for the mean over seeds: resample the seeds with replacement, take the mean,
report the 2.5 and 97.5 percentiles. The seed is the unit of replication, so the interval covers RL variance.
"""
from __future__ import annotations

import math

import numpy as np

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def bootstrap_mean(values, resamples: int = 10000, seed: int = 0) -> list[float]:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(resamples, len(v)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
