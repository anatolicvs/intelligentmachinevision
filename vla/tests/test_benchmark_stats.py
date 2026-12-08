"""Tests of vla/vla_lab/benchmark_stats.py (lesson A of third_party/_digests/iclr26_vla.md).

Run from the repository root:
  pixi run --frozen python -m pytest -q vla/tests/test_benchmark_stats.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_lab import benchmark_stats as bs  # noqa: E402


@pytest.mark.parametrize("k,n", [(0, 20), (1, 20), (16, 20), (20, 20), (49, 50), (490, 500), (495, 500), (1980, 2000)])
def test_wilson_matches_scipy(k, n):
    """Independent implementation: scipy.stats.binomtest(...).proportion_ci(method="wilson")."""
    ref = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    low, high = bs.wilson_interval(k, n)
    assert low == pytest.approx(ref.low, abs=1e-12)
    assert high == pytest.approx(ref.high, abs=1e-12)


def test_wilson_stays_in_unit_interval_and_brackets_the_estimate():
    for n in (1, 5, 50, 500):
        for k in range(n + 1):
            low, high = bs.wilson_interval(k, n)
            assert 0.0 <= low <= k / n <= high <= 1.0


def test_wilson_rejects_bad_counts():
    for k, n in [(-1, 10), (11, 10), (0, 0)]:
        with pytest.raises(ValueError):
            bs.wilson_interval(k, n)


def test_500_trials_at_98_percent_spans_about_three_points():
    """The LIBERO case of the lesson: 490 of 500."""
    low, high = bs.wilson_interval(490, 500)
    assert 0.960 < low < 0.966 and 0.988 < high < 0.992


def test_99_vs_98_percent_on_500_trials_is_not_distinguishable():
    assert not bs.distinguishable(495, 500, 490, 500)
    low, high = bs.difference_interval(495, 500, 490, 500)
    assert low < 0.0 < high


def test_a_large_gap_is_distinguishable_and_the_rule_is_symmetric():
    assert bs.distinguishable(495, 500, 450, 500)
    assert bs.distinguishable(450, 500, 495, 500)
    low, high = bs.difference_interval(495, 500, 450, 500)
    low_r, high_r = bs.difference_interval(450, 500, 495, 500)
    assert low == pytest.approx(-high_r) and high == pytest.approx(-low_r)


def test_newcombe_interval_covers_the_true_difference_about_95_percent():
    """Coverage by simulation (ours): 20000 pairs of experiments at p1 = 0.95, p2 = 0.90, n = 100."""
    rng = np.random.default_rng(0)
    p1, p2, n, sims = 0.95, 0.90, 100, 20000
    s1, s2 = rng.binomial(n, p1, sims), rng.binomial(n, p2, sims)
    covered = 0
    for a, b in zip(s1, s2):
        low, high = bs.difference_interval(int(a), n, int(b), n)
        covered += low <= p1 - p2 <= high
    assert 0.94 <= covered / sims <= 0.975


def test_exact_power_agrees_with_simulation():
    rng = np.random.default_rng(1)
    p1, p2, n, sims = 0.95, 0.85, 100, 20000
    s1, s2 = rng.binomial(n, p1, sims), rng.binomial(n, p2, sims)
    hits = np.mean([bs.distinguishable(int(a), n, int(b), n) for a, b in zip(s1, s2)])
    assert bs.detection_power(p1, p2, n) == pytest.approx(hits, abs=0.012)


def test_false_alarm_rate_is_at_most_about_five_percent():
    for p, n in [(0.5, 100), (0.9, 100), (0.98, 500)]:
        assert bs.detection_power(p, p, n) <= 0.056


def test_power_grows_with_trials():
    powers = [bs.detection_power(0.99, 0.98, n) for n in (50, 500, 2000, 5000)]
    assert powers == sorted(powers)
    assert powers[1] < 0.5 < powers[-1]


def test_trials_needed_gives_about_the_requested_power():
    """The closed formula is an approximation; the exact power at that n must be near 80 %."""
    for p1, p2 in [(0.99, 0.98), (0.95, 0.90), (0.8, 0.6)]:
        n = bs.trials_needed(p1, p2, power=0.8)
        assert 0.72 <= bs.detection_power(p1, p2, n) <= 0.88
    with pytest.raises(ValueError):
        bs.trials_needed(0.9, 0.9)


def test_smallest_detectable_gap_shrinks_with_trials():
    gaps = [bs.smallest_detectable_gap(0.95, n) for n in (20, 100, 500)]
    assert gaps[0] > gaps[1] > gaps[2] > 0.0
    assert bs.detection_power(0.95, 0.95 - gaps[1], 100) >= 0.8 - 1e-6


def test_calvin_average_length_and_its_inverse():
    assert bs.calvin_average_length(1.0) == 5.0
    assert bs.calvin_average_length(0.0) == 0.0
    for avg in (3.75, 4.0, 4.5):
        assert bs.calvin_average_length(bs.calvin_step_success(avg)) == pytest.approx(avg, abs=1e-9)
    assert bs.calvin_step_success(4.5) > bs.calvin_step_success(4.0) > 0.9


def test_calvin_standard_error_agrees_with_simulation():
    rng = np.random.default_rng(2)
    p, chains, reps = 0.95, 1000, 2000
    ok = rng.random((reps, chains, 5)) < p
    lengths = np.cumprod(ok, axis=2).sum(axis=2)  # tasks solved in a row
    assert lengths.mean() == pytest.approx(bs.calvin_average_length(p), abs=0.01)
    assert lengths.mean(axis=1).std() == pytest.approx(bs.calvin_standard_error(p, chains), rel=0.08)


def test_post_rules_of_thumb():
    """The thresholds are statements of the post (section "Practitioner's Guide ...")."""
    assert bs.post_verdict("libero_spatial", 96.0) == "expected"
    assert bs.post_verdict("libero_spatial", 94.0) == "below"
    assert bs.post_verdict("libero_long", 92.0) == "expected"
    assert bs.post_verdict("calvin_abc", 4.2) == "expected"
    assert bs.post_verdict("calvin_abc", 4.6) == "strong"
    assert bs.post_verdict("calvin_abc", 3.9) == "below"
    assert bs.post_verdict("calvin_d", 3.8) == "expected"
    assert bs.post_verdict("calvin_d", 4.1) == "strong"
    assert bs.post_verdict("calvin_abcd", 4.4) == "below"
    assert bs.post_verdict("simpler_google_robot", 75.0) == "expected"
    with pytest.raises(KeyError):
        bs.post_verdict("unknown_benchmark", 1.0)
