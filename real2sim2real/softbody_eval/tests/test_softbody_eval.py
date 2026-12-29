"""Tests of the soft-body evaluation stage that run on a CPU without the simulator (ours).

    pixi run --frozen -e pora python -m pytest -q real2sim2real/softbody_eval/tests
"""

import json
import math
import pathlib

import numpy as np
import pytest

from real2sim2real.softbody_eval import metrics
from real2sim2real.softbody_eval.run_eval import episode_ids, window_success

HERE = pathlib.Path(__file__).resolve().parents[1]


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def bisect(f, lo, hi):
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("k,n", [(0, 16), (5, 27), (14, 16), (22, 27), (27, 27), (1, 1)])
def test_clopper_pearson_matches_the_binomial_tails(k, n):
    # Independent: the exact interval ends solve P(X >= k | p) = 0.025 and P(X <= k | p) = 0.025.
    lo, hi = metrics.clopper_pearson(k, n)
    if k > 0:
        assert abs(lo - bisect(lambda p: (1 - binom_cdf(k - 1, n, p)) - 0.025, 0, 1)) < 1e-6
    else:
        assert lo == 0.0
    if k < n:
        assert abs(hi - bisect(lambda p: 0.025 - binom_cdf(k, n, p), 0, 1)) < 1e-6
    else:
        assert hi == 1.0


@pytest.mark.parametrize("k,n", [(0, 16), (5, 27), (22, 27), (16, 16), (130, 200)])
def test_wilson_ends_solve_the_score_equation(k, n):
    # The Wilson ends are the p with |k/n - p| = z sqrt(p (1 - p) / n).
    z = 1.959963984540054
    lo, hi = metrics.wilson(k, n)
    for p in (lo, hi):
        if 0 < p < 1:
            assert abs(abs(k / n - p) - z * math.sqrt(p * (1 - p) / n)) < 1e-9
    assert lo <= k / n <= hi


def test_pearson_matches_numpy():
    rng = np.random.default_rng(0)  # exact identity; the seed only picks test data
    for _ in range(20):
        a, b = rng.random(9), rng.random(9)
        assert abs(metrics.pearson(a, b) - np.corrcoef(a, b)[0, 1]) < 1e-12


def test_mmrv_cases():
    # Same order: 0. One swapped pair (0.2 vs 0.9 in sim order reversed): each of the two gets the gap 0.7.
    assert metrics.mmrv([0.1, 0.5, 0.9], [0.2, 0.6, 0.8]) == 0.0
    assert abs(metrics.mmrv([0.9, 0.5, 0.1], [0.2, 0.5, 0.9]) - (0.7 + 0.4 + 0.7) / 3) < 1e-12
    # A permutation of the policies leaves it unchanged.
    s, r = [0.3, 0.8, 0.5, 0.1], [0.4, 0.6, 0.7, 0.0]
    for perm in ([1, 0, 3, 2], [3, 2, 1, 0]):
        assert abs(metrics.mmrv(np.take(s, perm), np.take(r, perm)) - metrics.mmrv(s, r)) < 1e-12


def test_episode_split_covers_each_episode_once():
    for n in (16, 27, 200):
        for world in (1, 3, 4, 8):
            ids = sorted(i for r in range(world) for i in episode_ids(n, r, world))
            assert ids == list(range(n))


def test_window_rule_needs_thirty_frames():
    assert not window_success([True] * 29 + [False] * 71)
    assert window_success([False] * 70 + [True] * 30)


def test_paper_counts_decoded_exactly():
    data = json.loads((HERE / "results" / "paper_figure4.json").read_text())["points"]
    assert len(data) == 52
    assert max(abs(p["gap_points"]) for p in data) < 0.05
    n_by_task = {"toy_packing": 20, "rope_routing": 27, "t_block_pushing": 16}
    for p in data:
        assert p["episodes"] == n_by_task[p["task"]] and 0 <= p["successes"] <= p["episodes"]
    pick = {(p["task"], p["policy"], p["iteration"], p["domain"]): p["successes"] for p in data}
    # Two values that the text of Section IV-C names: toy packing DP peaks at 5,000 and drops by 7,000.
    assert pick[("toy_packing", "DP", 5000, "sim")] > pick[("toy_packing", "DP", 7000, "sim")]
    assert pick[("toy_packing", "DP", 5000, "real")] > pick[("toy_packing", "DP", 7000, "real")]
