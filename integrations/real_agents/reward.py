# SPDX-License-Identifier: Apache-2.0
"""The world-graph reward of REAL (paper, appendix "Detailed Reward Configuration").

Two switches separate the text of the paper from the code of the release:

keys="instance"   each object keeps its id (the text: a world graph maps receptacles to instances)
keys="category"   objects become category names first (upstream environment.py,
                  _convert_world_graph_to_category), so two teddy bears are the same thing
ask="ambiguous"   a query pays only when it can resolve something, once for each task (our reading of
                  "valid disambiguation query" and of the difficulty-conditioned budget)
ask="always"      each of the first three queries pays (upstream mcp_diff_reward.py, _compute_ask_reward)
"""
from __future__ import annotations

from collections import Counter

from .world import Event, World

W = {"match": 1.5, "all": 2.0, "progress": 2.0, "reverse": -0.5, "wrong_place": -2.0, "pick": 0.3,
     "transit": 0.5, "recover": 1.0, "ask": 1.0, "time": -0.03, "severe": -0.5, "moderate": -0.3}


def content_diff(before: dict, after: dict, key) -> list[tuple[str, str, str]]:
    """Signed changes of the contents: (object, receptacle, 'add' or 'remove')."""
    out = []
    for r in before:
        a, b = (Counter(map(key, g[r]["content"])) for g in (before, after))
        out += [(o, r, "add") for o in (b - a).elements()] + [(o, r, "remove") for o in (a - b).elements()]
    return out


class Reward:
    def __init__(self, world: World, keys: str = "instance", ask: str = "ambiguous", aux: bool = True):
        self.w, self.ask_rule = world, ask
        cats = {i.name: i.category for i in world.task.items}
        self.key = (lambda n: n) if keys == "instance" else cats.__getitem__
        task = world.task
        self.goal = content_diff(task.initial_graph(), task.goal_graph(), self.key)
        self.todo = list(self.goal)
        if aux:         # navigation and door targets: shaping only
            self.todo += [("visit", task.src, ""), ("visit", task.dest, "")]
            self.todo += [("door", r, s) for r, _, d in task.receptacles if d and r in (task.src, task.dest)
                          for s in ("open", "closed")]
        self.total = len(self.todo)
        self.before = world.snapshot()
        self.target = self.key(task.target)
        self.n = self.paid_asks = 0
        self.complete = self.picked = self.wrong_pick = self.recovered = False

    def goal_left(self) -> int:
        return sum(t in self.goal for t in self.todo)

    def __call__(self, e: Event) -> float:
        w, r = self.w, 0.0
        self.n += 1
        moved = e.ok and e.tool in ("pick", "place")      # only these change the contents
        events = content_diff(self.before, w.graph, self.key) if moved else []
        if e.ok and e.tool == "navigate_to":
            events.append(("visit", w.at, ""))
        if e.ok and e.tool in ("open", "close"):
            state = "open" if e.tool == "open" else "closed"
            if state == "open" or ("door", w.at, "open") not in self.todo:
                events.append(("door", w.at, state))
        left = len(self.todo)
        for ev in events:
            if ev in self.todo:
                self.todo.remove(ev)
                r += W["match"]
            elif ev[2] in ("add", "remove"):
                flip = (ev[0], ev[1], "remove" if ev[2] == "add" else "add")
                if flip in self.goal:
                    r += W["reverse"]
                elif ev[2] == "add" and any(g[0] == ev[0] and g[2] == "add" for g in self.goal):
                    r += W["wrong_place"]
        r += W["progress"] * (left - len(self.todo)) / self.total
        if not self.complete and self.goal_left() == 0:
            self.complete = True
            r += W["all"]
        if e.tool == "pick" and e.ok:
            if self.key(w.hand) == self.target:
                if not self.picked:
                    r += W["pick"] + W["transit"]
                    self.picked = True
                    if self.wrong_pick and not self.recovered:
                        r += W["recover"]
                        self.recovered = True
            else:
                self.wrong_pick = True
        if e.tool == "ask":
            useful = w.task.vague and w.marker_kind == "object" and len(w.markers) > 1
            limit = 3 if self.ask_rule == "always" else 1
            if self.paid_asks < limit and (useful or self.ask_rule == "always"):
                self.paid_asks += 1
                r += W["ask"]
        if self.n > 3:
            r += W["time"]
        r += W.get(e.severity, 0.0)
        if moved:
            self.before = w.snapshot()
        return r
