"""Latency statistics. Pure Python, no imports from this package.

`percentile` uses linear interpolation between the two nearest ranks. This is the
default method of numpy.percentile ("linear"), so a test can compare the two.
"""

import math

QUANTILES = (50.0, 90.0, 95.0, 99.0, 99.9)


def percentile(sorted_values, q):
    """The q-th percentile (0 to 100) of a list that is sorted in ascending order."""
    n = len(sorted_values)
    if n == 0:
        raise ValueError("percentile of an empty list")
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"q must be in 0..100, got {q}")
    rank = (n - 1) * q / 100.0
    low = math.floor(rank)
    high = min(low + 1, n - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (rank - low)


def summarize(latencies_ms, duration_s, failed=0):
    """The numbers of one load level: count, failures, percentiles, mean and throughput.

    latencies_ms  latency of each request that got an answer
    duration_s    length of the measurement window
    failed        requests that got no answer before their deadline
    """
    values = sorted(float(v) for v in latencies_ms)
    out = {"count": len(values), "failed": int(failed), "duration_s": float(duration_s),
           "throughput_rps": len(values) / duration_s if duration_s > 0 else 0.0}
    if values:
        out["mean_ms"] = sum(values) / len(values)
        out["min_ms"] = values[0]
        out["max_ms"] = values[-1]
        for q in QUANTILES:
            out[f"p{q:g}_ms".replace(".", "_")] = percentile(values, q)
    return out


def quantile_curve(latencies_ms, points=101):
    """Latency at `points` evenly spaced percentiles from 0 to 100. Enough to draw the distribution."""
    values = sorted(float(v) for v in latencies_ms)
    if not values:
        return []
    return [percentile(values, 100.0 * i / (points - 1)) for i in range(points)]


def timeline(times_s, ok, latencies_ms, bin_s, t_end):
    """Counts and the largest latency for each time bin. `times_s` are request start times, 0 = start of the run."""
    bins = int(math.ceil(t_end / bin_s))
    good, bad, worst = [0] * bins, [0] * bins, [0.0] * bins
    for t, success, latency in zip(times_s, ok, latencies_ms):
        i = int(t / bin_s)
        if not 0 <= i < bins:
            continue
        if success:
            good[i] += 1
            worst[i] = max(worst[i], float(latency))
        else:
            bad[i] += 1
    return {"bin_s": bin_s, "ok": good, "failed": bad, "max_latency_ms": worst}


def longest_gap(success_times_s, t_from, t_to):
    """The longest time without a successful answer inside [t_from, t_to]. Returns (gap, start of the gap)."""
    marks = [t_from] + sorted(t for t in success_times_s if t_from <= t <= t_to) + [t_to]
    gap, start = 0.0, t_from
    for a, b in zip(marks, marks[1:]):
        if b - a > gap:
            gap, start = b - a, a
    return gap, start
