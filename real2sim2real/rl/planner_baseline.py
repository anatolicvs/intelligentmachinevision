"""The stronger scripted baseline: a list of approaches with a preview in a second engine, on the places of evaluate.py.

    $R2S_ROOT/envs/mmp/bin/python -m real2sim2real.rl.planner_baseline --robot-dir SCENE --out results/openarm_rl_planner.json

It reuses the job of openarm/preview_benchmark.py: every reachable approach is executed once in MuJoCo C. The planner
knows the true friction, which the learned policy does not. Rows: "default" is the scripted pick, run by preview_benchmark.py,
"preview_mmp" the choice of the preview, "any" says that at least one approach of the list works.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

FRICTIONS = (None, 0.2, 0.1, 0.05, 0.02)


def _job(args) -> dict:
    from ..openarm import preview_benchmark as B
    B.REPEATS = 1                                               # one noise seed
    B._mujoco_preview = lambda *a: ([], 0.0)                    # not needed here
    row = B._job(args)
    row.pop("mujoco_success", None)
    s = B.scores(row)
    return {"seed": row["seed"], "finger_friction": row["finger_friction"], "approaches": len(row["candidates"]),
            **{k: float(s[k]) for k in ("default", "first", "preview_mmp", "any")}}


def main(argv=None) -> None:
    from ..policy.rollout import wilson
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot-dir", type=Path, required=True)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    jobs = [(str(a.robot_dir), "scene", s, "nominal", fr) for fr in FRICTIONS for s in range(a.first_seed, a.first_seed + a.episodes)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = sorted(pool.imap_unordered(_job, jobs), key=lambda r: (-(r["finger_friction"] or 1.0), r["seed"]))
    table = []
    for fr in FRICTIONS:
        sel = [r for r in rows if r["finger_friction"] == fr]
        for who in ("default", "first", "preview_mmp", "any"):
            k = int(sum(r[who] for r in sel))
            table.append({"finger_friction": "upstream 1.0" if fr is None else fr, "who": who, "episodes": len(sel), "successes": k,
                          "wilson95": list(wilson(k, len(sel)))})
            print(table[-1])
    a.out.write_text(json.dumps({"jitter_m": 0.03, "seeds": [a.first_seed, a.first_seed + a.episodes - 1], "table": table, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
