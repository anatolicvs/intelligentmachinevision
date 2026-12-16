# SPDX-License-Identifier: Apache-2.0
"""Freshness-first sending: the rules that keep a camera stream from building a queue of old frames.

A robot needs a decision about the newest frame, not about each frame. Two rules make this so:

1. Client: at most one request in flight for each stream, and a slot for one waiting frame. A newer frame
   replaces the waiting one; the replaced frame is dropped and counted. (`LatestSlot`)
2. Server: a request whose frame is older than `max_age_s` when a replica takes it is dropped before
   inference. (`admit`)

The other policy, "queue", sends every frame at once and lets the server work through a first-in first-out
queue. Both classes hold no locks and do no I/O: the asyncio client calls them from one event loop.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass
class LatestSlot:
    """One stream: the frame in flight and at most one waiting frame."""

    in_flight: object | None = None
    waiting: object | None = None
    dropped: int = 0
    sent: int = 0

    def offer(self, frame):
        """A new frame arrives. Returns the frame to send now, or None (it waits, or replaced a waiting one)."""
        if self.in_flight is None:
            self.in_flight = frame
            self.sent += 1
            return frame
        if self.waiting is not None:
            self.dropped += 1
        self.waiting = frame
        return None

    def done(self):
        """The answer for the frame in flight is back. Returns the waiting frame to send next, or None."""
        nxt, self.waiting = self.waiting, None
        self.in_flight = nxt
        if nxt is not None:
            self.sent += 1
        return nxt


def admit(capture_time_s: float, now_s: float, max_age_s: float | None) -> bool:
    """Server rule: take the request only if its frame is not older than max_age_s (None: take all)."""
    return max_age_s is None or now_s - capture_time_s <= max_age_s


def decision_age(answers, tick_times):
    """Age of the newest usable decision at each control tick.

    answers: list of (arrival time, capture time) of answers. At tick t the robot uses the answer with the
    newest capture time among those that arrived at or before t. Returns one age (t - capture) for each
    tick, or None before the first answer. Times in seconds; both lists in any order.
    """
    ans = sorted(answers)
    out, best, i = [], None, 0
    for t in sorted(tick_times):
        while i < len(ans) and ans[i][0] <= t:
            best = ans[i][1] if best is None else max(best, ans[i][1])
            i += 1
        out.append(None if best is None else t - best)
    return out
