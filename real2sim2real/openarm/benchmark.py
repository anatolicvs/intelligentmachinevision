"""Benchmark of the OpenArm scripted pick in one scene: success with the upstream finger friction and four controls.

    python -m real2sim2real.openarm.benchmark --scene $IMV_DATA/real2sim2real/scenes/openarm_truth --episodes 50

Rows: upstream friction (1.0), then 0.2, 0.05, 0.02 and 0.01. Seed 0 is the scanned layout. The other seeds move
the target by up to --jitter metres before the episode. The interval is the Wilson 95 % score interval over episodes.
The scene needs the robot stage (robot.openarm). Output: real2sim2real/results/openarm_benchmark_<scene>.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

from ..core.bundle import SceneBundle
from ..policy.rollout import wilson

REPO = Path(__file__).resolve().parents[2]
FRICTIONS = (None, 0.2, 0.05, 0.02, 0.01)


def _job(args):
    rdir, seed, jitter, fr = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    from ..plugins.robot_openarm import run_episode
    return run_episode(Path(rdir), seed, 0.0 if seed == 0 else jitter, fr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--jitter", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    rdir = SceneBundle(a.scene).stage_dir("robot")
    report = json.loads((rdir / "openarm_report.json").read_text())
    jobs = [(str(rdir), s, a.jitter, fr) for fr in FRICTIONS for s in range(a.episodes)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=1)
    table = []
    for fr in FRICTIONS:
        sel = [r for r in rows if r["finger_friction"] == fr]
        k = sum(r["success"] for r in sel)
        lo, hi = wilson(k, len(sel))
        table.append({"finger_friction": "upstream 1.0" if fr is None else fr, "episodes": len(sel), "successes": k,
                      "success_rate": k / len(sel), "wilson95": [lo, hi],
                      "failure_modes": {m: sum(r["failure_mode"] == m for r in sel) for m in sorted({r["failure_mode"] for r in sel})},
                      "lift_m_mean": sum(r["lift_m"] for r in sel) / len(sel),
                      "finger_normal_N_mean_success": (sum(r["finger_normal_N"] for r in sel if r["success"])
                                                       / max(1, k)) if k else None})
    out = a.out or REPO / "real2sim2real" / "results" / f"openarm_benchmark_{Path(a.scene).name}.json"
    out.write_text(json.dumps({"scene": Path(a.scene).name, "jitter_m": a.jitter, "seconds": round(time.time() - t0, 1),
                               "workers": a.workers, "robot": report, "table": table, "rows": rows}, indent=1) + "\n")
    for t in table:
        print(f"friction {t['finger_friction']}: {t['successes']} of {t['episodes']}, Wilson 95 % "
              f"{t['wilson95'][0]:.3f} to {t['wilson95'][1]:.3f}")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
