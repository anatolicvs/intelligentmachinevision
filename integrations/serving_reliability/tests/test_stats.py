"""Latency statistics against NumPy as the independent computation."""

import numpy as np
import pytest

from integrations.serving_reliability import stats


@pytest.mark.parametrize("size", [1, 2, 3, 10, 101, 1000])
def test_percentile_matches_numpy(size):
    values = np.random.default_rng(size).lognormal(0.0, 1.0, size)
    ordered = sorted(values.tolist())
    for q in (0, 1, 25, 50, 90, 95, 99, 99.9, 100):
        assert stats.percentile(ordered, q) == pytest.approx(np.percentile(values, q), rel=1e-12)


def test_percentile_rejects_bad_input():
    with pytest.raises(ValueError):
        stats.percentile([], 50)
    with pytest.raises(ValueError):
        stats.percentile([1.0], 101)


def test_summarize_numbers():
    latencies = [4.0, 1.0, 3.0, 2.0]  # not sorted on purpose
    out = stats.summarize(latencies, duration_s=2.0, failed=3)
    assert out["count"] == 4 and out["failed"] == 3
    assert out["throughput_rps"] == 2.0
    assert out["mean_ms"] == 2.5 and out["min_ms"] == 1.0 and out["max_ms"] == 4.0
    assert out["p50_ms"] == 2.5
    assert out["p99_ms"] == pytest.approx(np.percentile(latencies, 99))
    assert out["p99_9_ms"] == pytest.approx(np.percentile(latencies, 99.9))


def test_summarize_empty_window():
    out = stats.summarize([], duration_s=5.0, failed=2)
    assert out == {"count": 0, "failed": 2, "duration_s": 5.0, "throughput_rps": 0.0}


def test_quantile_curve_is_monotonic_and_spans_the_data():
    values = np.random.default_rng(0).exponential(2.0, 500)
    curve = stats.quantile_curve(values)
    assert len(curve) == 101
    assert curve[0] == values.min() and curve[-1] == values.max()
    assert all(a <= b for a, b in zip(curve, curve[1:]))
    assert curve[50] == pytest.approx(np.median(values))


def test_timeline_counts_each_request_once():
    times = [0.05, 0.15, 0.15, 0.95, 1.5]
    ok = [True, True, False, True, True]
    out = stats.timeline(times, ok, [1.0, 2.0, 9.0, 3.0, 4.0], bin_s=0.1, t_end=1.0)
    assert sum(out["ok"]) == 3 and sum(out["failed"]) == 1  # the request at 1.5 s is outside
    assert out["ok"][1] == 1 and out["failed"][1] == 1
    assert out["max_latency_ms"][1] == 2.0  # the failed request does not count for the latency
    assert len(out["ok"]) == 10


def test_longest_gap():
    gap, start = stats.longest_gap([0.1, 0.2, 0.9, 1.0], 0.0, 1.0)
    assert gap == pytest.approx(0.7) and start == pytest.approx(0.2)
    gap, start = stats.longest_gap([], 2.0, 5.0)  # no answer at all: the whole window
    assert gap == 3.0 and start == 2.0
