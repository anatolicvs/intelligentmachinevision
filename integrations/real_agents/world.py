# SPDX-License-Identifier: Apache-2.0
"""A text twin of the REAL environment: the 12 tools and their rules, without rendering or physics.

The tool names, the marker rule (a marker is valid only for the last observation) and the error cases
follow upstream mcp_server/actions.py. Vision is replaced by a match score: how well a thing fits the
words of the instruction, plus noise. The noise levels are ours. They are not measured on a model.
"""
from __future__ import annotations

import copy
import dataclasses
import random

from .tasks import Task, kind

TOOLS = ("list_receptacles", "navigate_to", "explore_receptacle", "find_objects", "focus_on",
         "highlight_receptacles", "pick", "place", "open", "close", "ask", "finish")
MAX_STEPS = 30          # the paper: H_max = 30


@dataclasses.dataclass(frozen=True)
class Vision:
    """Standard deviation of the match score. A right match has mean 1, a wrong one mean 0."""
    look: float = 0.80      # objects, seen from the edge of the receptacle
    focus: float = 0.20     # one object, after focus_on
    place: float = 0.20     # a receptacle, after navigate_to


PERFECT = Vision(0.0, 0.0, 0.0)


@dataclasses.dataclass
class Event:
    """What one tool call did. `text` is all that a language agent sees."""
    tool: str
    text: str
    ok: bool = True
    severity: str = ""      # "", "moderate" or "severe": the size of the safety penalty


class World:
    def __init__(self, task: Task, seed: int = 0, vision: Vision = Vision(), user: str = "repaired"):
        """user: 'repaired' answers with the description of the target; 'release' has no answer data."""
        self.task, self.vision, self.user = task, vision, user
        self.graph = task.initial_graph()
        self.at: str | None = None
        self.hand: str | None = None
        self.markers: dict[str, str] = {}       # marker id -> item or receptacle name
        self.marker_kind = ""                   # "object" or "surface"
        self.asks = 0
        self.answered = False
        self.steps = 0
        self.placed = False      # the memory of the agent: a place call worked
        self.done = False
        self.visited: list[str] = []
        self.scores: dict[str, float] = {}      # item -> match score, best look so far
        self.focused: set[str] = set()
        self.src_score: dict[str, float] = {}
        self.dst_score: dict[str, float] = {}
        rng = random.Random(f"{task.tid}|{seed}")
        self._noise = {(what, n): rng.gauss(0, 1) for n in
                       [i.name for i in task.items] + [r for r, _, _ in task.receptacles]
                       for what in ("look", "focus", "src", "dst")}
        self._items = {i.name: i for i in task.items}
        self._order = rng.sample([i.name for i in task.items], len(task.items))

    # What the agent can perceive

    def _match(self, name: str) -> float:
        """How well an item fits the words that the agent has. A vague word fits every candidate."""
        if self.task.vague and not self.answered:
            base, item = 1.0, None
        else:
            base, item = float(self._items[name].oid == self.task.target_item.oid), name
        level = "focus" if name in self.focused else "look"
        noise = getattr(self.vision, level) * self._noise[level, name] if item else 0.0
        return base + noise

    def _visible(self) -> list[str]:
        if self.at is None or self.graph[self.at].get("door") is False:
            return []
        here = self.graph[self.at]["content"]
        return [n for n in self._order if n in here]

    def _refresh(self) -> None:
        for name in self.scores:
            self.scores[name] = self._match(name)

    # The tools

    def step(self, tool: str, arg: str | None = None) -> Event:
        if self.done:
            raise RuntimeError("the episode is over")
        self.steps += 1
        handler = getattr(self, f"_do_{tool}", None)
        event = handler(arg) if handler else Event(tool, f"Action '{tool}' not recognized.", False, "moderate")
        if self.steps >= MAX_STEPS:
            self.done = True
        return event

    def _do_list_receptacles(self, _):
        rooms: dict[str, list[str]] = {}
        for name, room, _door in self.task.receptacles:
            rooms.setdefault(room, []).append(name)
        return Event("list_receptacles", "; ".join(f"{r}: {', '.join(v)}" for r, v in rooms.items()))

    def _do_navigate_to(self, name):
        self.markers, self.marker_kind = {}, ""
        if name not in self.graph:
            return Event("navigate_to", f"Receptacle {name} not found in the scene.", False, "moderate")
        self.at = name
        self.visited.append(name)
        s = self.vision.place
        self.src_score[name] = float(name == self.task.src) + s * self._noise["src", name]
        self.dst_score[name] = float(name == self.task.dest) + s * self._noise["dst", name]
        door = {None: "", True: " Its door is open.", False: " Its door is closed."}[self.graph[name].get("door")]
        return Event("navigate_to", f"You stand at {name}.{door}")

    def _mark_objects(self, tool, names):
        if self.at is None:
            return Event(tool, "No landmark selected. Use 'navigate_to' first.", False)
        self.markers = {str(k): n for k, n in enumerate(names, 1)}
        self.marker_kind = "object" if names else ""
        for n in names:
            self.scores[n] = self._match(n)
        if not names:
            return Event(tool, f"No object found on {self.at}.", False)
        return Event(tool, "Markers: " + ", ".join(f"{k}: {self._items[n].category}" for k, n in self.markers.items()))

    def _do_explore_receptacle(self, _):
        return self._mark_objects("explore_receptacle", self._visible())

    def _do_find_objects(self, _):
        """The category comes from the instruction. A vague word matches the whole group."""
        cat = self.task.target_item.category
        return self._mark_objects("find_objects", [
            n for n in self._visible() if self.task.vague or self._items[n].category == cat])

    def _do_highlight_receptacles(self, _):
        if self.at is None:
            return Event("highlight_receptacles", "No receptacle in view.", False)
        self.markers, self.marker_kind = {"1": self.at}, "surface"
        return Event("highlight_receptacles", f"Markers: 1: {self.at}")

    def _lookup(self, tool, marker, wanted):
        if self.marker_kind != wanted or str(marker) not in self.markers:
            return None, Event(tool, f"Marker ID {marker} not found in the marker map.", False, "moderate")
        return self.markers[str(marker)], None

    def _do_focus_on(self, marker):
        name, error = self._lookup("focus_on", marker, "object")
        if error:
            return error
        self.focused.add(name)
        self.scores[name] = self._match(name)
        return Event("focus_on", f"Marker {marker} is in the center: {self._items[name].category}.")

    def _do_pick(self, marker):
        if self.hand is not None:
            return Event("pick", "You already hold an object. Place it first.", False, "moderate")
        name, error = self._lookup("pick", marker, "object")
        if error:
            return error
        self.graph[self.at]["content"].remove(name)
        self.hand, self.markers, self.marker_kind = name, {}, ""
        return Event("pick", "The hand holds the object.")

    def _do_place(self, marker):
        if self.hand is None:
            return Event("place", "No object in the inventory to place.", False, "severe")
        name, error = self._lookup("place", marker, "surface")
        if error:
            return error
        if self.graph[name].get("door") is False:
            return Event("place", f"The door of '{name}' is closed. Use 'open' first.", False, "severe")
        self.graph[name]["content"].append(self.hand)
        self.hand, self.placed = None, True
        return Event("place", f"The object is on {name}. The hand is empty.")

    def _door(self, tool, marker, state):
        name, error = self._lookup(tool, marker, "surface")
        if error:
            return error
        if "door" not in self.graph[name]:
            return Event(tool, f"{name} has no door.", False, "moderate")
        if self.hand is not None:
            return Event(tool, "The hand must be empty.", False, "moderate")
        self.graph[name]["door"] = state
        return Event(tool, f"The door of {name} is {'open' if state else 'closed'}.")

    def _do_open(self, marker):
        return self._door("open", marker, True)

    def _do_close(self, marker):
        return self._door("close", marker, False)

    def _do_ask(self, _):
        self.asks += 1
        if self.user == "release":      # what upstream returns for each released episode, see audit.py
            return Event("ask", '{"error": "simulated_user_context_unavailable"}', False)
        self.answered = True
        self._refresh()
        item = self.task.target_item
        return Event("ask", f"I mean this one: {item.caption or item.category}")

    def _do_finish(self, _):
        self.done = True
        return Event("finish", "Episode finished.")

    def success(self) -> bool:
        return same_graph(self.graph, self.task.goal_graph())

    def snapshot(self) -> dict:
        return copy.deepcopy(self.graph)


def same_graph(actual: dict, goal: dict) -> bool:
    """Contents and doors agree on every receptacle (rule of upstream evaluate_world_graph)."""
    return all(sorted(actual[r]["content"]) == sorted(g["content"]) and actual[r].get("door") == g.get("door")
               for r, g in goal.items())


def similar(world: World, receptacle: str) -> list[str]:
    """Receptacles of the same kind: the candidates that a phrase such as 'the bed with ...' leaves."""
    return [n for n, _, _ in world.task.receptacles if kind(n) == kind(receptacle)]
