# SPDX-License-Identifier: Apache-2.0
"""Statistics against numpy and against a brute-force inversion of the score test."""

import math
import random

import numpy as np
import pytest

from integrations.policy_api import stats


@pytest.mark.parametrize("q", [0, 1, 50, 95, 99, 100])
def test_percentile_matches_numpy(q):
    rng = random.Random(q)
    v = [rng.expovariate(1.0) for _ in range(257)]
    assert stats.percentile(v, q) == pytest.approx(float(np.percentile(v, q)))


def score_interval_brute(k, n, z=stats.Z95, steps=200001):
    """All p on a fine grid that the score test does not reject: |k/n - p| <= z sqrt(p (1 - p) / n)."""
    ph = k / n
    keep = [i / (steps - 1) for i in range(steps)
            if abs(ph - i / (steps - 1)) <= z * math.sqrt(max(i / (steps - 1) * (1 - i / (steps - 1)), 0) / n)]
    return min(keep), max(keep)


@pytest.mark.parametrize("k,n", [(0, 10), (3, 10), (10, 10), (45, 128), (120, 128)])
def test_wilson_matches_score_test_inversion(k, n):
    lo, hi = stats.wilson(k, n)
    blo, bhi = score_interval_brute(k, n)
    assert lo == pytest.approx(blo, abs=2e-5)
    assert hi == pytest.approx(bhi, abs=2e-5)


def test_latency_summary_and_bootstrap():
    v = list(range(1, 101))
    s = stats.latency_summary(v)
    assert (s["count"], s["p50_ms"], s["max_ms"]) == (100, 50.5, 100)
    b = stats.bootstrap_mean(v)
    assert b["mean"] == 50.5
    assert b["ci95"][0] < 50.5 < b["ci95"][1]
    # The interval width is close to 2 * 1.96 * sd / sqrt(n) for this large symmetric sample.
    se = float(np.std(v, ddof=1)) / 10
    assert b["ci95"][1] - b["ci95"][0] == pytest.approx(2 * 1.96 * se, rel=0.1)
    assert stats.latency_summary([]) == {"count": 0}
