# SPDX-License-Identifier: Apache-2.0
"""Compares two reward settings, instance and category. Each check runs upstream code on the released episodes."""
from __future__ import annotations

from collections import Counter

from . import upstream
from .planner import run
from .tasks import FAMILIES, Task, load_raw, parse
from .world import PERFECT, World


def rollout(task: Task, pick: str, close: bool = True) -> list[tuple[dict, str | None]]:
    """World graphs of a clean episode that moves `pick` from the source to the destination."""
    g = task.initial_graph()
    frames = []

    def add(hand=None):
        frames.append(({r: {**v, "content": list(v["content"])} for r, v in g.items()}, hand))
    for r in (task.src, task.dest):
        if "door" in g[r]:
            g[r]["door"] = True
            add()
    g[task.src]["content"].remove(pick)
    add(pick)
    g[task.dest]["content"].append(pick)
    add()
    for r in (task.src, task.dest):
        if "door" in g[r] and close:
            g[r]["door"] = False
            add()
    return frames


def upstream_return(task: Task, ep: dict, frames: list, by_category: bool) -> tuple[float, bool]:
    """Sum of the upstream world-graph reward, and whether upstream calls the task complete."""
    cat = {i.name: i.category for i in task.items}
    conv = (lambda g: upstream.to_categories(g, ep, task.target_item.category)) if by_category else (lambda g: g)
    held = (lambda n: cat[n]) if by_category else (lambda n: n)
    fn = upstream.rl_file("mcp_diff_reward").MCPDiffRewardWithPartialCredit({})
    upstream.quiet(fn.reset, conv(task.initial_graph()), conv(task.goal_graph()))
    total = sum(upstream.quiet(fn.compute_reward, conv(g), held(hand) if hand else None)[0] for g, hand in frames)
    return total, fn.is_done()


def audit() -> dict:
    raw = load_raw()
    tasks = [parse(f, d) for f, d in raw]
    context = upstream.main_file("mcp_server/interaction.py").build_simulated_user_context
    score = upstream.main_file("agents/common.py").evaluate_world_graph
    out = {f: Counter() for f in FAMILIES}
    for (fam, doc), task in zip(raw, tasks):
        c, ep = out[fam], doc["episodes"][0]
        c["tasks"] += 1
        # 1. The scripted agent with perfect vision solves the episode under the upstream score.
        w = World(task, vision=PERFECT)
        run(w)
        c["solved by the scripted agent"] += score(w.graph, task.goal_graph())
        # 2. Answer data for the ask tool.
        c["ask has an answer"] += bool(context(ep, fallback_category=task.target_item.category))
        # 3. The goal graph stored in the YAML file, against a correct final state.
        ids = {i.name: i.oid for i in task.items}
        final = {r: {**v, "content": [ids[n] for n in v["content"]]} for r, v in task.goal_graph().items()}
        c["stored goal accepts the correct final state"] += score(final, ep["goal_world_graph"])
        # 4. A wrong object of the same category at the source.
        rivals = [i.name for i in task.items if i.place == task.src and i.name != task.target
                  and i.category == task.target_item.category]
        if rivals:
            c["same-category rival"] += 1
            right, wrong = (rollout(task, n) for n in (task.target, rivals[0]))
            assert score(right[-1][0], task.goal_graph()) and not score(wrong[-1][0], task.goal_graph())
            a, b = (upstream_return(task, ep, f, by_category=True) for f in (right, wrong))
            c["category reward: wrong object pays the same"] += abs(a[0] - b[0]) < 1e-9 and b[1]
            a, b = (upstream_return(task, ep, f, by_category=False) for f in (right, wrong))
            c["instance reward: wrong object pays the same"] += abs(a[0] - b[0]) < 1e-9
        # 5. The door stays open at the end.
        if any(d for n, _, d in task.receptacles if n in (task.src, task.dest)):
            c["needs a closed door"] += 1
            frames = rollout(task, task.target, close=False)
            done = upstream_return(task, ep, frames, by_category=True)[1]
            c["open door: reward says complete, score says failed"] += (
                done and not score(frames[-1][0], task.goal_graph()))
    return {f: dict(c) for f, c in out.items()} | {"scenes": sorted({d["scene_id"] for _, d in raw})}


if __name__ == "__main__":
    import json
    print(json.dumps(audit(), indent=1))
