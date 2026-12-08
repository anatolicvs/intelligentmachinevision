"""Tests of stats.py: win rates, intervals, length matching, pairwise accuracy (numbers by hand)."""

import numpy as np
import pytest

from stats import cluster_bootstrap, length_matched, mean_ci, pair_outcomes, pairwise_accuracy, win_rate


def test_pair_outcomes_win_tie_loss():
    pol = {("a", 0): 2.0, ("a", 1): 1.0, ("b", 0): 0.0, ("c", 0): 5.0}
    base = {("a", 0): 1.0, ("a", 1): 1.0, ("b", 0): 3.0}
    assert pair_outcomes(pol, base) == {"a": [1.0, 0.5], "b": [0.0]}


def test_win_rate_counts_and_point():
    pol = {(str(i), 0): float(i % 4 != 0) for i in range(100)}  # 75 wins, 25 ties
    base = {(str(i), 0): 0.0 for i in range(100)}
    w = win_rate(pol, base, n_boot=500)
    assert w["n_pairs"] == 100 and w["wins"] == 75 and w["ties"] == 25
    assert w["win_rate"] == pytest.approx(0.875)
    assert w["ci95"][0] < 0.875 < w["ci95"][1]


def test_cluster_bootstrap_keeps_groups_together():
    # Two prompts, each with 50 equal outcomes: only 2 independent units, so the interval must be wide.
    groups = [[1.0] * 50, [0.0] * 50]
    point, lo, hi = cluster_bootstrap(groups, n_boot=2000, seed=1)
    assert point == 0.5 and lo == 0.0 and hi == 1.0
    # The same 100 outcomes as 100 independent prompts give a narrow interval.
    point, lo, hi = cluster_bootstrap([[1.0]] * 50 + [[0.0]] * 50, n_boot=2000, seed=1)
    assert 0.38 < lo < 0.45 and 0.55 < hi < 0.62


def test_bootstrap_interval_covers_binomial_width():
    rng = np.random.default_rng(0)
    x = (rng.random(400) < 0.6).astype(float)
    point, lo, hi = cluster_bootstrap([[v] for v in x], n_boot=4000)
    se = np.sqrt(point * (1 - point) / len(x))
    assert hi - lo == pytest.approx(2 * 1.96 * se, rel=0.15)


def test_length_matched_drops_long_answers():
    pol = {("a", 0): 1.0, ("b", 0): 1.0}
    base = {("a", 0): 0.0, ("b", 0): 0.0}
    plen = {("a", 0): 100, ("b", 0): 300}
    blen = {("a", 0): 90, ("b", 0): 100}
    p, b = length_matched(pol, base, plen, blen, ratio=1.25)
    assert set(p) == {("a", 0)} and set(b) == {("a", 0)}


def test_mean_ci_and_pairwise_accuracy():
    m = mean_ci({"a": [1.0, 3.0], "b": [2.0]}, n_boot=200)
    assert m["mean"] == pytest.approx(2.0) and m["n"] == 3
    acc = pairwise_accuracy([1.0, 2.0, 0.0, 5.0], [0.0, 3.0, 0.0, 1.0], n_boot=200)
    assert acc["accuracy"] == pytest.approx((1 + 0 + 0.5 + 1) / 4)
