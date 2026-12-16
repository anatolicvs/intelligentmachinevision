# SPDX-License-Identifier: Apache-2.0
"""The analysis of the message logs, on streams that we make by hand."""
import pytest
from k8slab.robot import stream_report


def frames(times):
    return [{"t": t, "event": "frame", "stamp": round(t * 1e9)} for t in times]


def targets(times, delay=0.01, fresh=True):
    return [{"t": t + delay, "event": "target", "stamp": round(t * 1e9), "fresh": fresh} for t in times]


GRID = [round(i * 0.05, 2) for i in range(400)]        # 20 s at 20 Hz


def test_perfect_stream():
    r = stream_report(frames(GRID), targets(GRID), 5.0, 15.0)
    assert r["gap_s"] == pytest.approx(0.05)
    assert (r["lost"], r["duplicates"], r["stopped_s"], r["open"]) == (0, 0, 0, False)
    assert r["frames"] == pytest.approx(9.5 * 20, abs=1)


def test_gap_inside_the_window():
    got = [t for t in GRID if not 7.0 <= t < 9.0]
    stops = [{"t": 7.46, "event": "stopped"}, {"t": 9.01, "event": "moving"}]
    r = stream_report(frames(GRID), targets(got) + stops, 5.0, 15.0)
    assert r["gap_s"] == pytest.approx(2.05)
    assert r["gap_start"] == pytest.approx(6.96)
    assert r["lost"] == 40
    assert r["stopped_s"] == pytest.approx(1.55)
    assert not r["open"]


def test_gap_that_starts_before_the_window_counts_in_full():
    got = [t for t in GRID if not 4.5 <= t < 6.0]
    assert stream_report(frames(GRID), targets(got), 5.0, 15.0)["gap_s"] == pytest.approx(1.55)


def test_stream_that_never_comes_back():
    got = [t for t in GRID if t < 10.0]
    r = stream_report(frames(GRID), targets(got), 5.0, 15.0)
    assert r["open"] and r["gap_s"] == pytest.approx(15.0 - 9.96)
    assert r["lost"] == pytest.approx(4.5 * 20, abs=1)


def test_duplicates_are_not_fresh_and_not_lost():
    two = sorted(targets(GRID) + targets(GRID, delay=0.02, fresh=False), key=lambda r: r["t"])
    r = stream_report(frames(GRID), two, 5.0, 15.0)
    assert r["duplicates"] == pytest.approx(200, abs=1)
    assert r["lost"] == 0 and r["gap_s"] == pytest.approx(0.05)


def test_no_message_at_all():
    r = stream_report(frames(GRID), [], 5.0, 15.0)
    assert r["open"] and r["gap_s"] == pytest.approx(10.0) and r["lost"] == r["frames"]
