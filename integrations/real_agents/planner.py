# SPDX-License-Identifier: Apache-2.0
"""A scripted agent. It uses only what the tools return, so it also writes the demonstrations."""
from __future__ import annotations

from .world import World, similar


def next_action(w: World, ask: bool, careful: bool = True) -> tuple[str, str | None]:
    """The next tool call. `ask`: query the user when the instruction is vague.

    `careful`: after a close look at a wrong object, look at the next one. Without it the agent follows the
    fixed plan of the released episodes: find, focus on the best match, pick that one.
    """
    task = w.task
    has_door = {n: d for n, _, d in task.receptacles}
    target_placed = w.hand is None and w.placed

    def goto(phrase_scores: dict, options: list[str]) -> str | None:
        """None: stand at the best candidate. Else: the receptacle to visit next."""
        good = [r for r in options if phrase_scores.get(r, -9) > 0.5]
        fresh = [r for r in options if r not in phrase_scores]
        best = good[0] if good else (fresh[0] if fresh else max(options, key=lambda r: phrase_scores[r]))
        return None if best == w.at else best

    def surface(tool: str):
        return (tool, "1") if w.marker_kind == "surface" else ("highlight_receptacles", None)

    sources, dests = similar(w, task.src), similar(w, task.dest)
    if target_placed:
        for r, state in w.graph.items():        # the agent opened this door itself, so it knows its state
            if state.get("door"):
                return surface("close") if w.at == r else ("navigate_to", r)
        return "finish", None
    if w.hand is not None:
        move = goto(w.dst_score, dests)
        return ("navigate_to", move) if move else surface("place")
    if has_door[task.dest] and w.graph[task.dest]["door"] is False:     # open first: the hand is free now
        move = goto(w.dst_score, dests)
        return ("navigate_to", move) if move else surface("open")
    move = goto(w.src_score, sources)
    if move:
        return "navigate_to", move
    if w.graph[w.at].get("door") is False:
        return surface("open")
    if w.marker_kind != "object":
        return "find_objects", None
    if ask and task.vague and not w.answered and w.asks == 0:
        return "ask", None
    seen = [m for m in w.markers if w.markers[m] in w.focused]
    if seen and not careful:
        return "pick", seen[0]
    best = max(w.markers, key=lambda m: w.scores[w.markers[m]])
    if w.markers[best] not in w.focused:
        return "focus_on", best
    return "pick", best


def run(w: World, ask: bool = True, careful: bool = True, trace: list | None = None) -> bool:
    """One episode. Returns the success."""
    while not w.done:
        tool, arg = next_action(w, ask, careful)
        event = w.step(tool, arg)
        if trace is not None:
            trace.append((tool, arg, event.text))
    return w.success()

