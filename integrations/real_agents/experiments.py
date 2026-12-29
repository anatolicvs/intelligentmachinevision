# SPDX-License-Identifier: Apache-2.0
"""Runs the lesson: audit, scripted agents, and the training sweep. Writes results/*.json.

    python -m integrations.real_agents.experiments audit
    python -m integrations.real_agents.experiments sweep --seeds 8 --workers 64
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import pathlib
import statistics as st
import time

import torch

from .audit import audit
from .planner import run
from .tasks import FAMILIES, load_tasks, survey
from .train import RL, clone, demonstrations, evaluate, reinforce, summarize, tensorboard
from .world import World

RESULTS = pathlib.Path(__file__).parent / "results"
EVAL_SEEDS = range(5)       # noise draws for each of the 241 episodes

# Each variant changes the first one in the named fields only.
VARIANTS = {
    "clone only": None,
    "RL, instance reward": {},
    "RL, category reward": {"keys": "category"},
    "RL, every ask pays": {"ask": "always"},
    "RL, release reward": {"keys": "category", "ask": "always", "aux": False},
    "RL, user without answers": {"user": "release"},
    "RL, token ratio (GRPO)": {"ratio": "token"},
    "RL, NGRPO advantage": {"adv": "ngrpo"},
}


def scripted() -> dict:
    """The scripted agent on the 241 episodes with four habits."""
    tasks, out = load_tasks(), {}
    for name, ask, careful, user in (("ask + check", True, True, "repaired"), ("ask, fixed plan", True, False, "repaired"),
                                     ("never ask, check", False, True, "repaired"),
                                     ("never ask, fixed plan", False, False, "repaired"),
                                     ("ask + check, release user", True, True, "release")):
        worlds = [World(t, 77_000 + s, user=user) for s in EVAL_SEEDS for t in tasks]
        for w in worlds:
            run(w, ask, careful)
        out[name] = summarize(worlds)
    return out


def one(job: tuple[str, int, int]) -> dict:
    name, seed, steps = job
    torch.set_num_threads(1)
    t0 = time.time()
    policy, history = clone(demonstrations(400, seed), 10, seed), []
    cfg = VARIANTS[name]
    if cfg is not None:
        log = tensorboard(f"{name.replace(' ', '_').replace(',', '')}/seed{seed}")
        policy, history = reinforce(policy, RL(steps=steps, **cfg), seed, log=log)
        if log:
            log.close()
    user = (cfg or {}).get("user", "repaired")
    return {"variant": name, "seed": seed, "eval": evaluate(policy, load_tasks(), EVAL_SEEDS, user=user),
            "history": [{k: round(v, 4) for k, v in h.items()} for h in history], "seconds": round(time.time() - t0, 1)}


def summary(runs: list[dict]) -> dict:
    """Mean over the seeds, standard deviation, questions for each episode, and a paired test
    (Wilcoxon, same seeds, no correction for the number of tests) against `RL, instance reward`."""
    from scipy.stats import wilcoxon
    rate = lambda v, f: [r["eval"][f]["success"] / r["eval"][f]["n"] for r in runs if r["variant"] == v]
    out = {}
    for v in VARIANTS:
        out[v] = {}
        for f in FAMILIES:
            x, base = rate(v, f), rate("RL, instance reward", f)
            asks = [r["eval"][f]["asks"] for r in runs if r["variant"] == v]
            out[v][f] = {"mean": round(100 * st.mean(x), 1), "sd": round(100 * st.stdev(x), 1),
                         "asks": round(st.mean(asks), 2), "p": None if x == base else float(f"{wilcoxon(x, base).pvalue:.2g}")}
    return out


def write(name: str, data) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("audit", "sweep"))
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=RL.steps)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="sweep.json")
    a = ap.parse_args()
    if a.what == "audit":
        write("audit.json", {"survey": survey(load_tasks()), "audit": audit(), "scripted": scripted()})
        return
    jobs = [(v, s, a.steps) for s in range(a.seeds) for v in VARIANTS]
    with cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
        runs = []
        for r in pool.map(one, jobs):
            runs.append(r)
            print(r["variant"], r["seed"], r["seconds"], {k: round(v["success"] / v["n"], 3) for k, v in r["eval"].items()},
                  {k: round(v["asks"], 2) for k, v in r["eval"].items()}, flush=True)
    write(a.out, {"steps": a.steps, "eval_seeds": len(EVAL_SEEDS), "summary": summary(runs), "runs": runs})


if __name__ == "__main__":
    main()
