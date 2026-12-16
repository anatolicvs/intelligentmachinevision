# SPDX-License-Identifier: Apache-2.0
"""Statistics of the project: percentiles, latency summaries, Wilson and bootstrap intervals. Pure Python.

`percentile` interpolates linearly between the two nearest ranks, as numpy.percentile does by default,
so a test can compare the two. `wilson` is the score interval of a binomial proportion.
"""

from __future__ import annotations

import math
import random

Z95 = 1.959963984540054


def percentile(values, q: float) -> float:
    v = sorted(float(x) for x in values)
    if not v:
        raise ValueError("percentile of an empty list")
    rank = (len(v) - 1) * q / 100.0
    lo = math.floor(rank)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (rank - lo)


def latency_summary(ms) -> dict:
    """count, mean, p50, p95, p99 and max of a list of latencies in ms (empty list: count 0 only)."""
    ms = [float(x) for x in ms]
    if not ms:
        return {"count": 0}
    return {"count": len(ms), "mean_ms": sum(ms) / len(ms), "p50_ms": percentile(ms, 50),
            "p95_ms": percentile(ms, 95), "p99_ms": percentile(ms, 99), "max_ms": max(ms)}


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95 % Wilson score interval of k successes in n trials."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def proportion(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": [lo, hi]}


def bootstrap_mean(values, n_boot: int = 4000, seed: int = 0) -> dict:
    """Mean and 95 % percentile-bootstrap interval of the mean."""
    v = [float(x) for x in values]
    if not v:
        return {"n": 0, "mean": None, "ci95": [None, None]}
    rng = random.Random(seed)
    n = len(v)
    means = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"n": n, "mean": sum(v) / n, "ci95": [percentile(means, 2.5), percentile(means, 97.5)]}
