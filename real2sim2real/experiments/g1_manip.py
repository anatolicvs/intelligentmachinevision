"""G1 pick, carry and place by friction: walking check of the solver change, expert success, grip bench.

    python -m real2sim2real.experiments.g1_manip --robot-dir SCENE/robot/robot.g1 \
        --out real2sim2real/results/g1_expert_tabletop_r2s.json

1. Walking check. compose() raises the solver iterations and switches to elliptic cones (robots/g1.py).
   The walking policy runs on the plain g1_loco model under the training options and under the
   composed options: EPISODES episodes of 20 s, random commands, random arm and finger targets
   (the protocol of robots/g1_loco/evaluate.py). Same seeds for both settings.
2. Expert. Seeds 0-49 (the recorded demonstrations) and held-out seeds 1000-1199, GuardedSim on.
3. Friction ablation. The robot stage again with hand friction 0.01 to 1.0 (a temporary folder), the
   expert on the first seeds: the target leaves the table only when friction times the squeeze carries
   its weight.
4. Grip bench. The expert grasps and lifts the target, then holds it still for 2 s (GuardedSim):
   creep in the hand frame. Then a bench load pulls the target down, 1 N more every 0.1 s, while the
   walking policy keeps the robot standing, until the target moves 3 mm in the hand. This step writes
   xfrc_applied on purpose and runs plain mj_step: a measurement outside any episode, never a demonstration.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from ..plugins import robot_g1 as P  # noqa: E402
from ..robots import g1 as G  # noqa: E402
from ..robots.g1_loco import arms as Arms  # noqa: E402
from ..robots.g1_loco import evaluate as E  # noqa: E402
from ..robots.g1_loco import layout as L  # noqa: E402
from ..robots.g1_loco import model as M  # noqa: E402

TRAIN_SOLVER = {"cone": "pyramidal", "impratio": 1.0, "iterations": 3, "ls_iterations": 5}
SLIP_LIMIT_M = 0.003


def _walk_episode(args) -> dict:
    """evaluate.run_episode with the solver options set on the model (no payload)."""
    import mujoco
    from ..robots.g1_loco.player import G1LocoPlayer
    solver, ep, seed, seconds = args
    rng = np.random.default_rng([seed, ep])
    rng.integers(2)  # the payload side draw of evaluate.run_episode, kept for identical streams
    model = M.build_model()
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC if solver["cone"] == "elliptic" else mujoco.mjtCone.mjCONE_PYRAMIDAL
    model.opt.impratio, model.opt.iterations, model.opt.ls_iterations = (
        solver["impratio"], solver["iterations"], solver["ls_iterations"])
    p = G1LocoPlayer(None, model=model)
    arm = Arms.TargetSequence(p.ix.default_arm, p.ix.arm_range, rng)
    hand = Arms.TargetSequence(p.ix.default_hand, p.ix.hand_range, rng)
    cmd, hold = Arms.sample_command(rng), rng.uniform(*E.CMD_HOLD_S)
    p.reset(yaw=float(rng.uniform(-np.pi, np.pi)), command=cmd, arm_pose=arm.current())
    since, seg, rows, fell = 0.0, 0, [], None
    for t in range(int(round(seconds / L.CTRL_DT))):
        p.step(cmd, arm.current(), hand.current())
        arm.advance(L.CTRL_DT)
        hand.advance(L.CTRL_DT)
        since += L.CTRL_DT
        if p.fallen():
            fell = (t + 1) * L.CTRL_DT
            break
        rows.append([seg, since >= E.SETTLE_S, *cmd, *p.base_velocity()])
        if since >= hold:
            cmd, hold, since, seg = Arms.sample_command(rng), rng.uniform(*E.CMD_HOLD_S), 0.0, seg + 1
    return {"ep": ep, "side": "none", "fell_at": fell, "rows": np.asarray(rows, dtype=np.float64)}


def walking_check(episodes: int, seconds: float, seed: int, workers: int) -> dict:
    out = {"episodes": episodes, "seconds": seconds, "seed": seed, "protocol": "robots/g1_loco/evaluate.py"}
    with mp.get_context("fork").Pool(workers) as pool:
        for name, solver in (("train_solver", TRAIN_SOLVER), ("composed_solver", G.SOLVER)):
            eps = pool.map(_walk_episode, [(solver, i, seed, seconds) for i in range(episodes)])
            s = E.summarize(eps)
            out[name] = {"solver": solver, **{k: s[k] for k in (
                "falls", "fall_rate_ci95", "segment_err_xy_l2_mean", "segment_err_yaw_mean", "step_err_xy_l2",
                "stand_drift_speed_mean")}}
    return out


# -- grip bench --------------------------------------------------------------------------------
class _BenchStepper:
    """Plain mj_step for the bench load (the guard refuses xfrc_applied on an object, by design)."""

    def __init__(self, m, d):
        self.m, self.d = m, d

    def step(self, ctrl):
        import mujoco
        self.d.ctrl[:] = ctrl
        mujoco.mj_step(self.m, self.d)


_ENV: G.G1Env | None = None


def _bench_init(robot_dir: str) -> None:
    global _ENV
    task = G.Task.from_json(json.loads((Path(robot_dir) / "task.json").read_text()))
    _ENV = G.G1Env(Path(robot_dir) / task.raw["scene_xml"], task)


def _bench(seed: int, hold_s: float = 2.0, max_load_n: float = 150.0) -> dict:
    env = _ENV
    env.reset(seed)
    r = G.Expert(env).run(stop_after="lift")
    t = env.task.target
    b, site, m, d = env.body[t], env.grasp_site, env.m, env.d

    def in_grip():
        return d.site_xmat[site].reshape(3, 3).T @ (env.object_center(t) - d.site_xpos[site])
    out = {"seed": seed, "lifted": r.get("lifted"), "close_force_N": r.get("close_force_N")}
    if not r.get("lifted"):
        return out
    hold = env._last.copy()
    p0 = in_grip()
    for _ in range(int(hold_s * G.CONTROL_HZ)):
        env.step(hold)
    f, thumb, finger = env.hand_force(t)
    weight = float(m.body_subtreemass[b] * -m.opt.gravity[2])
    out.update(creep_mm_per_s=float(1000 * np.linalg.norm(in_grip() - p0) / hold_s), hand_normal_N=float(f),
               thumb_and_finger=bool(thumb and finger), mass_kg=float(m.body_subtreemass[b]), weight_N=weight)
    env.player.sim = _BenchStepper(m, d)  # bench load from here on: outside any episode
    p0 = in_grip()
    load = 0.0
    while load < max_load_n:
        load += 1.0
        d.xfrc_applied[b, 2] = -load
        env.step(hold)
        if np.linalg.norm(in_grip() - p0) > SLIP_LIMIT_M or env.fell:
            break
    d.xfrc_applied[b] = 0.0
    out.update(slip_load_N=load, held_total_N=load - 1.0 + weight, safety_factor=(load - 1.0 + weight) / weight,
               stopped_by="fall" if env.fell else "slip" if load < max_load_n else "load_limit")
    return out


def grip_bench(robot_dir: Path, seeds: list[int], workers: int) -> dict:
    with mp.get_context("spawn").Pool(min(workers, len(seeds)), initializer=_bench_init,
                                      initargs=(str(robot_dir),)) as pool:
        rows = pool.map(_bench, seeds, chunksize=1)
    held = [r for r in rows if "slip_load_N" in r]
    return {"rows": rows, "held_total_N_min": min((r["held_total_N"] for r in held), default=None),
            "safety_factor_min": min((r["safety_factor"] for r in held), default=None),
            "creep_mm_per_s_max": max((r["creep_mm_per_s"] for r in held), default=None)}


def friction_ablation(robot_dir: Path, values: list[float], seeds: list[int], workers: int) -> dict:
    scene = robot_dir.parents[1]  # SCENE/robot/robot.g1
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for mu in values:
            rdir = Path(tmp) / f"mu_{mu:g}"
            rdir.mkdir()
            P.robot(scene, rdir, {"hand_friction": mu})
            s = P.summarize(P.run_many(rdir, seeds, None, workers=min(workers, len(seeds))))
            out[f"{mu:g}"] = {k: s[k] for k in ("episodes", "successes", "failure_modes", "close_force_N_mean",
                                                "carry_force_min_N", "slip_mm_max")}
    return out


def _compact(rows: list[dict]) -> list[dict]:
    keys = ("seed", "success", "failure_mode", "heading_deg", "goal_distance_m", "close_force_N",
            "carry_force_min_N", "slip_mm", "stance1_error_m", "stance2_error_m", "ticks", "others_moved_max_m")
    return [{k: r.get(k) for k in keys} for r in rows]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", default="0:50")
    ap.add_argument("--heldout", default="1000:1200")
    ap.add_argument("--bench", default="0:10")
    ap.add_argument("--walk-episodes", type=int, default=100)
    ap.add_argument("--ablation", type=float, nargs="*", default=[0.01, 0.02, 0.05, 0.3, 1.0])
    ap.add_argument("--ablation-seeds", default="0:20")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    rng = lambda s: list(range(*(int(x) for x in s.split(":"))))  # noqa: E731
    task = json.loads((a.robot_dir / "task.json").read_text())
    res = {"robot": task["robot"], "task": task["instruction"], "goal_region": task["goal_region"],
           "contacts": task["contacts"], "control_hz": task["control_hz"], "walk_policy_hz": task["walk_policy_hz"],
           "physics_timestep": task["physics_timestep"], "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    t0 = time.time()
    res["walking_check"] = walking_check(a.walk_episodes, 20.0, 2026, a.workers)
    for name, seeds in (("recorded_seeds", rng(a.seeds)), ("heldout_seeds", rng(a.heldout))):
        rows = P.run_many(a.robot_dir, seeds, None, workers=min(a.workers, len(seeds)))
        res[name] = {"seeds": [seeds[0], seeds[-1]], **P.summarize(rows), "rows": _compact(rows)}
    res["friction_ablation"] = friction_ablation(a.robot_dir, a.ablation, rng(a.ablation_seeds), a.workers)
    res["grip_bench"] = grip_bench(a.robot_dir, rng(a.bench), a.workers)
    res["seconds"] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=P._json) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("recorded_seeds", "heldout_seeds", "grip_bench")},
                     indent=1, default=P._json))


if __name__ == "__main__":
    main()
