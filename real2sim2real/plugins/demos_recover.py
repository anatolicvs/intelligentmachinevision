"""Demos stage with recovery: picks of a moved object, and the recoveries from the picks that failed.

demos/demos.openarm_recover/
  episodes/NNNN_task.npz       a first try that worked: time, qpos, ctrl at 10 Hz
  episodes/NNNN_recovery.npz   a recovery that worked, from the failed state on
  episodes.jsonl               one line for each file: split, instruction, seed, arm
  ask_a_person.jsonl           the cases that no skill solved
  recover_stats.json

The two splits stay apart, as in NVlabs/Recova: "task" data teach the pick, "recovery" data teach the way back.
A failed try enters neither split.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.bundle import SceneBundle
from ..recovery import pick as R


def run(scene: Path, out: Path, params: dict) -> dict:
    out = Path(out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    rdir = SceneBundle(scene).stage_dir("robot")
    n, shift = int(params.get("n_episodes", 10)), float(params.get("shift_m", 0.08))
    sigma, tries = float(params.get("sigma_m", 0.0)), int(params.get("tries", 2))
    index, person = [], []
    for seed in range(1, n + 1):
        w, stale, _ = R.begin(rdir, seed, shift)
        plan = R.plan_pick(w, stale)
        if plan is None:
            raise ValueError("the scanned object is out of reach: run robot.openarm again with another target")
        w.sim.cut()
        R.grasp(w, plan)
        first = R.verify(w)
        base = {"seed": seed, "shift_m": shift}
        if first["success"]:
            split, record, extra = "task", w.sim.cut(), {"instruction": w.task["instruction"], "arm": w.side}
        else:
            rows = R.recover(w, "skill", first["failure"], plan, sigma, np.random.default_rng(seed), tries)
            if not rows or not rows[-1]["success"]:
                person.append({**base, "first_failure": first["failure"],
                               "last_failure": rows[-1]["failure"] if rows else first["failure"]})
                continue
            last = rows[-1]
            split, record = "recovery", last["record"]
            extra = {"instruction": last["instruction"], "arm": last["arm"], "after": last["after"], "try": len(rows)}
        name = f"episodes/{seed:04d}_{split}.npz"
        np.savez_compressed(out / name, **record)
        index.append({"file": name, "split": split, **base, **extra})
    (out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
    (out / "ask_a_person.jsonl").write_text("".join(json.dumps(r) + "\n" for r in person))
    count = {s: sum(r["split"] == s for r in index) for s in ("task", "recovery")}
    stats = {"episodes": n, "shift_m": shift, "sigma_m": sigma, **count, "ask_a_person": len(person),
             "success_rate": len(index) / max(1, n), "guard": "GuardedSim (core/audit.py)"}
    (out / "recover_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    return stats
