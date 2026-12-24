"""Does the scripted OpenArm pick survive small errors of the scene? Nine fixed variants, and one trap.

    python -m real2sim2real.r2s2r.robustness --scene $IMV_DATA/real2sim2real/scenes/openarm_truth

The nine variants are those of InSpatio-R2S2R (src/r2s2r/real2sim/assembly/world.py, VARIANTS): four pose shifts of 2 mm
and up to 2 degrees, friction and mass 25 % down and up, half the time step. Every variant runs the same seeds as the
base scene, so each comparison is paired.

The trap: a friction variant can change nothing. MuJoCo takes the friction of the geom with the higher priority, and only
at equal priority the larger of the two. The OpenArm fingers have priority 1, so the friction of the object never counts
in the grasp. Hence friction runs twice: "object" scales the objects only, "pair" also the hand. The rows "pair 5 %" and
"pair 1 %" look for the edge: both fingers together press with about 130 N, so a tin of 2.5 N needs a friction of only 0.02.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..core.bundle import SceneBundle
from ..policy.rollout import wilson

RESULTS = Path(__file__).resolve().parents[1] / "results"
VARIANTS = {
    "base": {},
    **{f"pose{s}": {"pose_seed": s} for s in (1, 2, 3, 4)},
    "friction object -25 %": {"object_mu": 0.75}, "friction object +25 %": {"object_mu": 1.25},
    "mass -25 %": {"mass": 0.75}, "mass +25 %": {"mass": 1.25}, "half step": {"step": 0.5},
    "friction pair -25 %": {"object_mu": 0.75, "hand_mu": 0.75}, "friction pair +25 %": {"object_mu": 1.25, "hand_mu": 1.25},
    "friction object 5 %": {"object_mu": 0.05},
    "friction pair 5 %": {"object_mu": 0.05, "hand_mu": 0.05}, "friction pair 1 %": {"object_mu": 0.01, "hand_mu": 0.01},
}


def movable_bodies(m) -> list[int]:
    import mujoco
    return [int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]


def apply(m, v: dict, hand: list[int]) -> None:
    """Change the compiled model in place, before the first step."""
    bodies = movable_bodies(m)
    solid = np.isin(m.geom_bodyid, bodies) & (m.geom_contype != 0)
    m.geom_friction[solid, 0] *= v.get("object_mu", 1.0)
    m.geom_friction[hand, 0] *= v.get("hand_mu", 1.0)
    m.body_mass[bodies] *= v.get("mass", 1.0)
    m.body_inertia[bodies] *= v.get("mass", 1.0)
    m.body_subtreemass[bodies] *= v.get("mass", 1.0)
    m.opt.timestep *= v.get("step", 1.0)


def shift(m, d, seed: int) -> None:
    """Each object moves 2 mm in its own direction and turns by up to 2 degrees about the vertical."""
    import mujoco
    rng = np.random.default_rng(seed)
    for b in movable_bodies(m):
        a = m.jnt_qposadr[m.body_jntadr[b]]
        ang, turn = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(-2, 2))
        d.qpos[a:a + 2] += 0.002 * np.array([np.cos(ang), np.sin(ang)])
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array([np.cos(turn / 2), 0, 0, np.sin(turn / 2)]), d.qpos[a + 3:a + 7])
        d.qpos[a + 3:a + 7] = q


def _job(args) -> dict:
    rdir, name, seed, jitter = args
    from ..plugins.robot_openarm import hand_geoms, run_episode
    v, side = VARIANTS[name], json.loads((Path(rdir) / "task.json").read_text())["arm"]
    r = run_episode(Path(rdir), seed, 0.0 if seed == 0 else jitter,
                    prepare=lambda m, rng: apply(m, v, hand_geoms(m, side)),
                    layout=(lambda m, d: shift(m, d, v["pose_seed"])) if "pose_seed" in v else None)
    return {"variant": name, **{k: r.get(k) for k in ("seed", "success", "failure_mode", "lift_m", "finger_normal_N", "weight_N")}}


def summarize(rows: list[dict]) -> list[dict]:
    base = {r["seed"]: r for r in rows if r["variant"] == "base"}
    out = []
    for name in VARIANTS:
        sel = [r for r in rows if r["variant"] == name]
        if not sel:
            continue
        k = sum(r["success"] for r in sel)
        out.append({"variant": name, "episodes": len(sel), "successes": k, "wilson95": wilson(k, len(sel)),
                    "unreachable": sum(r["failure_mode"] == "unreachable" for r in sel),
                    "lost": sum(base[r["seed"]]["success"] and not r["success"] for r in sel),
                    "gained": sum(r["success"] and not base[r["seed"]]["success"] for r in sel),
                    "identical_lift": sum(r["lift_m"] == base[r["seed"]]["lift_m"] for r in sel)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--jitter", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--out", type=Path, default=RESULTS / "r2s2r_robustness.json")
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    rdir, t0 = SceneBundle(a.scene).stage_dir("robot"), time.time()
    jobs = [(str(rdir), n, s, a.jitter) for n in VARIANTS for s in range(a.episodes)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=4)
    table = summarize(rows)
    a.out.write_text(json.dumps({"scene": a.scene.name, "episodes": a.episodes, "jitter_m": a.jitter,
                                 "seconds": round(time.time() - t0, 1), "table": table, "rows": rows}, indent=1) + "\n")
    for t in table:
        print(f"{t['variant']:24s} {t['successes']:3d}/{t['episodes']}  no reachable grasp {t['unreachable']:2d}  lost {t['lost']:2d}  gained {t['gained']:2d}  "
              f"same lift to the last bit {t['identical_lift']:3d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
