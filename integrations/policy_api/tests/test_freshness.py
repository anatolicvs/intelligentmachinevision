# SPDX-License-Identifier: Apache-2.0
"""Freshness-first sending and the age of the decision in use."""

import random

import pytest

from integrations.policy_api import freshness as fr


def test_latest_slot_keeps_only_the_newest_waiting_frame():
    s = fr.LatestSlot()
    assert s.offer(1) == 1          # idle: send at once
    assert s.offer(2) is None       # busy: waits
    assert s.offer(3) is None       # replaces 2
    assert s.offer(4) is None       # replaces 3
    assert s.done() == 4            # the newest waiting frame goes next
    assert s.done() is None
    assert (s.sent, s.dropped) == (2, 2)
    assert s.offer(5) == 5


def test_latest_slot_counts_balance_in_a_random_run():
    rng = random.Random(0)
    s, offered = fr.LatestSlot(), 0
    for _ in range(5000):
        if rng.random() < 0.6:
            s.offer(offered)
            offered += 1
        elif s.in_flight is not None:
            s.done()
    pending = (s.in_flight is not None) and 0 or 0
    pending = int(s.waiting is not None)
    assert s.sent + s.dropped + pending == offered


def test_admit():
    assert fr.admit(10.0, 10.4, 0.5)
    assert not fr.admit(10.0, 10.6, 0.5)
    assert fr.admit(10.0, 99.0, None)


def brute_age(answers, t):
    usable = [c for a, c in answers if a <= t]
    return None if not usable else t - max(usable)


def test_decision_age_matches_brute_force():
    rng = random.Random(1)
    answers = [(c + rng.uniform(0.05, 2.0), c) for c in (rng.uniform(0, 20) for _ in range(60))]
    ticks = [k * 0.25 for k in range(100)]
    got = fr.decision_age(answers, ticks)
    for t, a in zip(ticks, got):
        b = brute_age(answers, t)
        assert (a is None and b is None) or a == pytest.approx(b)


def test_late_answer_for_old_frame_does_not_replace_newer_one():
    # Frame captured at 1.0 arrives at 3.0; frame captured at 2.0 arrives at 2.5.
    ages = fr.decision_age([(3.0, 1.0), (2.5, 2.0)], [2.6, 3.1])
    assert ages == pytest.approx([0.6, 1.1])
