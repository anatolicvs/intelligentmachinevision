"""Test a trained lift policy against the scripted pick, in MuJoCo C, under GuardedSim and with the physics of the scene file.

    $PY -m real2sim2real.rl.evaluate --robot-dir SCENE/robot/robot.openarm --runs RUN/seed0 RUN/seed1 --out results/x.json

Both start from the same function (start_episode), rest for 0.5 s, and end with the same rule (judge). A seed gives
both the same place of the target. The policy never trained in this engine with these settings: no 1 ms step, no noslip
passes. So the table also measures the change of the simulator.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

FRICTIONS = (None, 0.2, 0.1, 0.05, 0.02)


def load_player(run: Path):
    """The deterministic policy of a run on the CPU, for one world."""
    import yaml
    from dex_rl.utils.policy_player import PolicyPlayer
    import dex_rl.algos.ppo  # noqa: F401  registers PPO
    ckpt = run / json.loads((run / "policy.json").read_text())["checkpoint"]
    cfg = yaml.safe_load((ckpt.parents[1] / "configs" / "dex_rl_exp.yaml").read_text())
    return PolicyPlayer(str(ckpt), cfg, device="cpu", num_envs=1)


class Rollout:
    """One episode of a policy in MuJoCo C. The policy only sees task.observe and only sends motor commands."""

    def __init__(self, robot_dir: Path, seed: int, jitter_m: float, finger_friction: float | None):
        import mujoco
        import torch

        from ..core import audit as A
        from ..plugins import robot_openarm as P
        from . import task as K
        from .scene import read_scene
        self.mj, self.torch, self.P, self.K = mujoco, torch, P, K
        self.task, self.m, self.d, _, self.ctrl = P.start_episode(robot_dir, seed, jitter_m, finger_friction)
        self.sim = A.GuardedSim(self.m, self.d, self.task["movable"])
        for _ in range(int(round(0.5 / self.m.opt.timestep))):
            self.sim.step(self.ctrl)
        self.sc = read_scene(self.task, self.m, self.d)
        d, sc = self.d, self.sc
        self.z0 = float(d.xipos[sc.body, 2])
        self.neigh0 = d.xpos[sc.neighbours].copy()
        self.friction = float(self.m.geom_friction[sc.hand_geoms[0], 0])
        self.target = self._t(d.qpos[sc.q_adr])
        self.action, self.steps = torch.zeros((1, K.N_ACT)), 0
        self.substeps = int(round(1 / (K.CONTROL_HZ * self.m.opt.timestep)))

    def _t(self, x):
        return self.torch.as_tensor(np.array(x, dtype=np.float32))[None]

    def state(self):
        m, d, sc, t = self.m, self.d, self.sc, self._t
        self.mj.mj_kinematics(m, d), self.mj.mj_comPos(m, d)      # poses of this moment, as in lift_env.py
        touched = set(self.P.touching(m, d, sc.body))
        hand = {m.body(b).name for b in sc.hand_bodies}
        mat = d.xmat[sc.body].reshape(3, 3)
        return self.K.State(
            q=t(d.qpos[sc.q_adr]), qd=t(d.qvel[sc.v_adr]), target=self.target, action=self.action,
            grip_pos=t(d.site_xpos[sc.site]), grip_mat=t(d.site_xmat[sc.site].reshape(3, 3)), obj_pos=t(d.xipos[sc.body]),
            obj_mat=t(mat), obj_vel=t(d.qvel[sc.obj_v:sc.obj_v + 6]), grasp_point=t(d.xpos[sc.body] + mat @ sc.grasp_local),
            z0=t(self.z0), step=t(float(self.steps)), touch=t([float(m.body(b).name in touched) for b in sc.fingers]),
            other=t(float(bool(touched - hand))),
            neighbours_m=t(np.linalg.norm(d.xpos[sc.neighbours] - self.neigh0, axis=1).sum()),
            friction=t(self.friction), mass=t(1.0))

    def step(self, action) -> None:
        K, sc, d = self.K, self.sc, self.d
        self.action = action.clamp(-1, 1)
        self.target = K.next_target(self.action, self.target, self._t(d.qpos[sc.q_adr]), sc.frame)
        self.ctrl[sc.act] = K.motor_command(self.target, self._t(d.qfrc_bias[sc.v_adr[:7]]), sc.frame)[0].numpy()
        for _ in range(self.substeps):
            self.sim.step(self.ctrl)
        self.steps += 1

    def verdict(self) -> dict:
        self.mj.mj_forward(self.m, self.d)
        return self.P.judge(self.m, self.d, self.sc.side, self.sc.target, self.z0)


def policy_episode(robot_dir: Path, player, seed: int, jitter_m: float, finger_friction: float | None) -> dict:
    r = Rollout(robot_dir, seed, jitter_m, finger_friction)
    for _ in range(r.K.STEPS):
        policy, _ = r.K.observe(r.state(), r.sc.frame)
        r.step(player.step({"obs": policy}))
    s = r.state()
    return {"seed": seed, "finger_friction": finger_friction, **r.verdict(), "neighbours_moved_m": float(s.neighbours_m)}


_PLAYERS: dict = {}


def _job(args) -> dict:
    robot_dir, run, seed, jitter, fr = args
    import torch
    torch.set_num_threads(1)
    if run is None:
        from ..plugins.robot_openarm import run_episode
        row = run_episode(Path(robot_dir), seed, jitter, fr)
        return {"who": "script", **{k: row.get(k) for k in ("seed", "finger_friction", "success", "failure_mode", "lift_m")}}
    if run not in _PLAYERS:
        _PLAYERS[run] = load_player(Path(run))
    return {"who": Path(run).name, **policy_episode(Path(robot_dir), _PLAYERS[run], seed, jitter, fr)}


def table(rows: list[dict]) -> list[dict]:
    """Successes for each friction: the script, each policy, and all policies together."""
    from ..policy.rollout import wilson
    out = []
    names = sorted({r["who"] for r in rows})
    for fr in FRICTIONS:
        for who in (*names, "all policies"):
            sel = [r for r in rows if r["finger_friction"] == fr and (r["who"] == who or (who == "all policies" and r["who"] != "script"))]
            if sel:
                k = sum(r["success"] for r in sel)
                modes = [r["failure_mode"] for r in sel]
                out.append({"finger_friction": "upstream 1.0" if fr is None else fr, "who": who, "episodes": len(sel), "successes": k,
                            "wilson95": list(wilson(k, len(sel))), "failure_modes": {m: modes.count(m) for m in sorted(set(modes))}})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot-dir", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--first-seed", type=int, default=1000, help="seeds of the target place; the benchmark of the script used 0 to 49")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--jitter", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    seeds = range(a.first_seed, a.first_seed + a.episodes)
    jobs = [(str(a.robot_dir), None if run is None else str(run), s, a.jitter, fr) for fr in FRICTIONS for s in seeds for run in (None, *a.runs)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=4)
    result = {"scene": a.robot_dir.parent.name, "engine": "MuJoCo C, 1 ms, options of the scene file, GuardedSim", "jitter_m": a.jitter,
              "seeds": [seeds[0], seeds[-1]], "seconds": round(time.time() - t0, 1), "training": [json.loads((r / "policy.json").read_text()) for r in a.runs],
              "table": table(rows), "rows": rows}
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    for t in result["table"]:
        print(f"friction {t['finger_friction']!s:>12}  {t['who']:<14} {t['successes']:>4} of {t['episodes']}  {t['wilson95'][0]:.3f} to {t['wilson95'][1]:.3f}  {t['failure_modes']}")


if __name__ == "__main__":
    main()
