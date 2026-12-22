"""demos.openarm_preview: the OpenArm pick with a parallel preview in a second physics engine before the motion.

The default plan (demos.openarm_pick) takes the first approach that the arm reaches. This plugin lists all reachable
approaches, simulates each one several times under pose, friction and mass noise in Metamorphysics (arXiv
2612.29337, section III-C), and executes the one with the best success rate once in MuJoCo, under GuardedSim. The
two engines share no contact solver, so the preview does not see the outcome of the execution.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..core import mmp_preview as V
from ..core.bundle import SceneBundle
from ..robots import openarm as O
from ..robots import openarm_preview as C
from .robot_openarm import grasp_z, run_episode


def _one(args) -> dict:
    """The copies of one candidate, on one CPU thread. GPU kernels of the wheel need a newer architecture: README."""
    snap, path, draws, noise, seed, torque, device = args
    import metamorphysics as mmp
    if device == "cpu":
        mmp.set_cpu_options(threads=1)
    return V.preview(snap, [path], draws, noise, seed, device, torque)


def merge(results: list[dict]) -> dict:
    keys = ("success", "lift_m", "grip_distance_m", "neighbour_moved_m")
    return {**{k: np.concatenate([r[k] for r in results]) for k in keys},
            "copies": sum(r["copies"] for r in results), "hinge_gap_m": max(r["hinge_gap_m"] for r in results)}


def previewed(m, d, task: dict, ik, fp, draws: int = 8, seed: int = 0, noise: V.Noise | None = None,
              torque_nm: float = V.TORQUE_NM, device="cpu", pool=None) -> tuple[list, dict | None]:
    """All candidates of this state and their preview result. pool: an executor, one task for each candidate."""
    side = task["arm"]
    cands = C.candidates(ik, fp.center, grasp_z(fp), fp.center - O.shoulder_xy(m, d, side))
    if not cands:
        return [], None
    snap, q0 = C.snapshot(m, d, task), d.qpos[ik.qadr].copy()
    jobs = [(snap, C.palm_path(m, d, side, q0, c.qs), draws, noise, seed, torque_nm, device) for c in cands]
    return cands, merge(list((pool.map if pool else map)(_one, jobs)))


def demos(scene: Path, out: Path, params: dict) -> dict:
    """The episodes of demos.openarm_pick, each one with a preview before the motion."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    rdir = SceneBundle(scene).stage_dir("robot")
    n, jitter = int(params.get("n_episodes", 10)), float(params.get("jitter_m", 0.03))
    fr, draws = params.get("finger_friction"), int(params.get("draws", 8))
    workers = int(params.get("workers") or len(os.sched_getaffinity(0)))
    device, t0, rows = params.get("device", "cpu"), time.time(), []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for s in range(n):
            info: dict = {}

            def planner(m, d, task, ik, fp):
                t = time.time()
                cands, res = previewed(m, d, task, ik, fp, draws, s, device=device, pool=pool)
                if not cands:
                    return None
                k = V.choose(res)
                info.update(candidates=len(cands), chosen=k, approach=cands[k].key(), copies=res["copies"],
                            predicted=float(res["success"][k].mean()), predicted_first=float(res["success"][0].mean()),
                            preview_seconds=round(time.time() - t, 2))
                return cands[k].tilt_deg, cands[k].qs

            row = run_episode(rdir, s, 0.0 if s == 0 else jitter, fr, planner=planner)
            rows.append({**row, "preview": info})
    succ = sum(r["success"] for r in rows)
    secs = [r["preview"]["preview_seconds"] for r in rows if r["preview"]]
    stats = {"episodes": n, "successes": succ, "success_rate": succ / max(n, 1), "jitter_m": jitter,
             "finger_friction": fr if fr is not None else "upstream (1.0)", "draws": draws, "device": device,
             "failure_modes": {k: sum(r["failure_mode"] == k for r in rows) for k in {r["failure_mode"] for r in rows}},
             "lift_m_mean": float(np.mean([r["lift_m"] for r in rows])),
             "preview_seconds_median": float(np.median(secs)) if secs else None, "workers": workers,
             "seconds": round(time.time() - t0, 1), "guard": "GuardedSim (core/audit.py)"}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "demo_stats.json").write_text(json.dumps({**stats, "rows": rows}, indent=1) + "\n")
    return stats
