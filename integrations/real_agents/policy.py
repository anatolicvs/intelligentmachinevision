# SPDX-License-Identifier: Apache-2.0
"""A small tool-calling policy. One decision is one or two tokens: the tool, then its argument.

It stands in for the 8B vision-language model of the paper. It reads numbers, not words or pixels.
The compact memory h_t of the paper is here the set of facts that `features` keeps.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .tasks import kind
from .world import MAX_STEPS, TOOLS, World

N_STATE, N_CAND, MAX_CAND = 25, 12, 24


def features(w: World, last_ok: bool) -> tuple[list[float], list[str], list[list[float]]]:
    """State numbers, the names of the possible arguments, and numbers for each argument."""
    t = w.task
    src_kind, dst_kind = kind(t.src), kind(t.dest)
    held, objects = w.hand is not None, w.marker_kind == "object"
    s_here, d_here = w.src_score.get(w.at, 0.0), w.dst_score.get(w.at, 0.0)
    best = sorted((w.scores[n] for n in w.markers.values()), reverse=True) if objects else []
    door_here = w.graph[w.at].get("door") if w.at else None
    left_open = any(v.get("door") for v in w.graph.values())
    dest_has_door = any(d for n, _, d in t.receptacles if n == t.dest)
    opened = any(v.get("door") for r, v in w.graph.items() if r == t.dest)
    fresh = lambda k, seen: sum(kind(n) == k and n not in seen for n, _, _ in t.receptacles) / 4
    state = [
        1.0, held, w.placed, w.at is None, s_here, d_here, s_here > 0.5, d_here > 0.5,
        objects, w.marker_kind == "surface", len(best) / 3 if best else 0.0, best[0] if best else 0.0,
        best[0] - best[1] if len(best) > 1 else 0.0,
        max((w.scores[n] for n in w.markers.values() if n in w.focused), default=0.0) if objects else 0.0,
        any(n in w.focused for n in w.markers.values()) if objects else 0.0,
        t.vague, w.answered, w.asks / 3, not last_ok, door_here is False, door_here is True,
        left_open, dest_has_door and not opened, fresh(src_kind, w.src_score), w.steps / MAX_STEPS]
    names, rows = [], []
    for n, _, _ in t.receptacles:
        s, d, seen = w.src_score.get(n, 0.0), w.dst_score.get(n, 0.0), n in w.src_score
        rows.append([1.0, 0.0, kind(n) == src_kind, kind(n) == dst_kind, seen, s, d, n == w.at,
                     bool(w.graph[n].get("door")), 0.0, 0.0, 0.0])
        names.append(n)
    if objects:
        for m, n in w.markers.items():
            rows.append([0.0, 1.0, 0, 0, 0, 0, 0, 0, 0, w.scores[n], n in w.focused, w.scores[n] - best[0]])
            names.append(m)
    return [float(x) for x in state], names, [[float(x) for x in r] for r in rows]


class Policy(nn.Module):
    def __init__(self, width: int = 64):
        super().__init__()
        self.tool = nn.Sequential(nn.Linear(N_STATE, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                                  nn.Linear(width, len(TOOLS)))
        self.arg = nn.Sequential(nn.Linear(N_STATE + N_CAND + len(TOOLS), width), nn.Tanh(), nn.Linear(width, 1))

    def tool_logp(self, state):
        return self.tool(state).log_softmax(-1)

    def arg_logp(self, state, tool, cand, mask):
        """Log-probability of each candidate. A row without a candidate gives zeros."""
        hot = torch.nn.functional.one_hot(tool, len(TOOLS)).float()
        ctx = torch.cat([state, hot], -1).unsqueeze(1).expand(-1, cand.shape[1], -1)
        score = self.arg(torch.cat([ctx, cand], -1)).squeeze(-1).masked_fill(~mask, -1e9)
        return score.log_softmax(-1)


def pad(rows: list[list[list[float]]]) -> torch.Tensor:
    """Candidate rows of several decisions as one tensor, padded with zeros."""
    out = np.zeros((len(rows), MAX_CAND, N_CAND), dtype=np.float32)
    for k, r in enumerate(rows):
        out[k, :len(r)] = r
    return torch.from_numpy(out)


def arg_mask(tool: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """Receptacles for navigate_to, markers for focus_on and pick, nothing for the other tools."""
    place = tool == TOOLS.index("navigate_to")
    item = (tool == TOOLS.index("focus_on")) | (tool == TOOLS.index("pick"))
    return place[:, None] & (cand[..., 0] == 1) | item[:, None] & (cand[..., 1] == 1)
