"""Success rate of the TidyBot scene of the Space, on held-out layouts and for each finger friction.

    python -m real2sim2real.space.benchmark --workers 16      # writes real2sim2real/results/space_tidybot.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

FRICTIONS = {0.7: 200, 0.2: 50, 0.05: 50, 0.02: 50}   # friction: number of layouts


def _job(args):
    from . import runner as R
    seed, friction = args
    result = R.simulate(next(iter(R.SCENES)), seed, friction)
    return {"seed": seed, "friction": friction, "success": bool(result["success"]), "failure_mode": result["failure_mode"]}


def main() -> None:
    from . import runner as R
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    name, scene = next(iter(R.SCENES.items()))
    R.scene_dir(scene)
    jobs = [(1000 + i, f) for f, n in FRICTIONS.items() for i in range(n)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=2)
    table = []
    for f, n in FRICTIONS.items():
        sel = [r for r in rows if r["friction"] == f]
        k = sum(r["success"] for r in sel)
        modes = sorted({r["failure_mode"] for r in sel if not r["success"]})
        table.append({"finger_friction": f, "successes": k, "episodes": n, "wilson95": R.wilson(k, n),
                      "failure_modes": {x: sum(r["failure_mode"] == x for r in sel) for x in modes}})
        print(table[-1])
    out = Path(__file__).resolve().parents[1] / "results" / "space_tidybot.json"
    out.write_text(json.dumps({"scene": f"{scene.repo}@{scene.revision}", "folder": scene.folder, "task": name,
                               "layouts": "seeds from 1000", "table": table, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
