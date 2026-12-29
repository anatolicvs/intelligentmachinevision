# SPDX-License-Identifier: Apache-2.0
"""Stage 5 with a learned policy: PPO learns a residual on top of the retargeted motion of the demonstration video.

The lesson's stage 5 sweeps one number (the squeeze of the pads). Upstream trains a residual policy with FlashSAC and
the CHORD reward instead (CHORD report, Sections 3.1 and 3.2, Appendix B). This module trains one with PPO on the
lesson's scene:

  reference   q_ref, box path and contact fingerprints from pipeline.run() on the demonstration video
  action      a residual (x, y, z, yaw, pad_l, pad_r) added to q_ref at each control step (20 Hz)
  reward      "object": object keypoint kernel + action cost
              "chord":  the same + contact wrench support + missed contact + unintended contact (ground.WEIGHTS)
  helper      the virtual object controller; "curriculum" lowers its scale over training (ground.VOC_SCHEDULE)

The test of the report: does a policy trained with the helper still lift the box once the helper is gone?

    PY=$IMV_DATA/video_to_data/pipelines/venv/bin/python
    $PY -m integrations.video_to_data.pipelines.residual_ppo --seeds 24 --iterations 1200 --workers 96 \
        --out integrations/video_to_data/results/residual_ppo_1200it.json
"""
from __future__ import annotations

import os

# One BLAS and torch thread for each worker: set before NumPy and torch load.
# ruff: noqa: E402
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import dataclasses
import json
import multiprocessing as mp
import pathlib
import time

import numpy as np

from integrations.video_to_data import ground, scene, wrench
from integrations.video_to_data.demo import SUBSTEPS, box_contacts
from integrations.video_to_data.geometry import keypoint_error, rotation_angle, rotation_vector

RESIDUAL_SCALE = np.array([0.02, 0.02, 0.02, 0.2, 0.012, 0.012])  # m, m, m, rad, m, m for an action of 1
OBS_DIM = 27


@dataclasses.dataclass(frozen=True)
class Variant:
    name: str
    reward: str        # "object" or "chord"
    curriculum: bool   # helper from full strength to zero over training; False: no helper at all


VARIANTS = {v.name: v for v in [
    Variant("object_curriculum", "object", True),
    Variant("chord_curriculum", "chord", True),
    Variant("object_no_helper", "object", False),
    Variant("chord_no_helper", "chord", False),
]}

EVAL_CASES = {  # factor on the sliding friction of all geoms (pads and box: 1.5), factor on the box mass
    "nominal": (1.0, 1.0),
    "low_friction": (0.5, 1.0),
    "heavy_box": (1.0, 1.5),
}


def load_reference() -> dict:
    """Stages 1 to 4 on the stored demonstration video: the inputs of stage 5."""
    from integrations.video_to_data import pipeline
    p = pipeline.run()
    return {"q_ref": np.asarray(p["q_ref"]), "box_pos": np.asarray(p["box_pos"]), "box_rot": np.asarray(p["box_rot"]),
            "prints": np.asarray(p["prints"]), "directions": np.asarray(p["directions"])}


class ResidualEnv:
    """One clip of the lesson's RobotSim as a step function. The episode is the whole clip."""

    def __init__(self, ref: dict, reward: str = "chord", friction_scale: float = 1.0, mass_scale: float = 1.0):
        self.sim = ground.RobotSim()
        self.ref, self.reward_kind = ref, reward
        self.friction = wrench.FRICTION  # the friction cone of the reward (upstream value), not the physics
        m = self.sim.model
        m.geom_friction[:, 0] *= friction_scale
        m.body_mass[self.sim.box_body] = self.sim.box_mass * mass_scale
        self.box_mass = self.sim.box_mass * mass_scale
        self.sim.box_mass = self.box_mass  # the helper carries the weight of this box
        self.steps = len(ref["q_ref"])
        self.voc_scale = 0.0

    def _obs(self) -> np.ndarray:
        d, k = self.sim.data, min(self.k, self.steps - 1)
        pos, rot = d.xpos[self.sim.box_body], d.xmat[self.sim.box_body].reshape(3, 3)
        q = d.qpos[self.sim.qpos_index]
        return np.concatenate((
            [k / self.steps],
            (q - self.ref["q_ref"][k]) / RESIDUAL_SCALE,
            (pos - self.ref["box_pos"][k]) / 0.05,
            rotation_vector(self.ref["box_rot"][k] @ rot.T),
            d.qvel[:3] / 0.5,
            self.ref["q_ref"][min(k + 1, self.steps - 1)] - self.ref["q_ref"][k],
            [self.contacts / 8.0, min(self.normal_force, 20.0) / 10.0],
            (self.ref["box_pos"][min(k + 5, self.steps - 1)] - pos) / 0.05,
        )).astype(np.float32)

    def reset(self) -> np.ndarray:
        mj, m, d = self.sim._mj, self.sim.model, self.sim.data
        mj.mj_resetData(m, d)
        d.qpos[:3] = self.ref["box_pos"][0]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.sim.qpos_index] = self.ref["q_ref"][0]
        d.ctrl[:] = self.ref["q_ref"][0]
        mj.mj_forward(m, d)
        self.k, self.contacts, self.normal_force, self.failed_at = 0, 0, 0.0, None
        return self._obs()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        mj, m, d, ref = self.sim._mj, self.sim.model, self.sim.data, self.ref
        self.k += 1
        k = self.k
        residual = np.clip(action, -1.0, 1.0) * RESIDUAL_SCALE
        d.ctrl[:] = np.clip(ref["q_ref"][k] + residual, scene.GRIPPER_LOWER, scene.GRIPPER_UPPER)
        for _ in range(SUBSTEPS):
            d.xfrc_applied[self.sim.box_body] = self.sim._voc_wrench(ref["box_pos"][k], ref["box_rot"][k], self.voc_scale)
            mj.mj_step(m, d)
        pos, rot = d.xpos[self.sim.box_body].copy(), d.xmat[self.sim.box_body].reshape(3, 3).copy()
        points, normals, forces = box_contacts(m, d, self.sim.pad_geoms, self.sim.box_geom, pos, rot, ground.PAD_SLOTS)
        self.contacts, self.normal_force = int((forces > 0).sum()), float(forces.sum())
        kp = keypoint_error(pos, rot, ref["box_pos"][k], ref["box_rot"][k])
        w = ground.WEIGHTS
        reward = w["object"] * np.exp(-kp / ground.OBJECT_VAR) + w["action"] * float(np.sum(residual ** 2) / 1e-4)
        info = {"pos_error": float(np.linalg.norm(pos - ref["box_pos"][k])),
                "rot_error_deg": float(np.degrees(rotation_angle(rot, ref["box_rot"][k]))), "keypoint_error": kp}
        robot_print = wrench.support(ref["directions"], points, normals, scene.BOX_RADIUS, self.friction)
        info["cws"] = wrench.cws_reward(ref["prints"][k], robot_print)
        if self.reward_kind == "chord":
            reward += (w["cws"] * info["cws"] + w["missed"] * wrench.missed_contact(ref["prints"][k], robot_print)
                       + w["unintended"] * wrench.unintended_contact(ref["prints"][k], robot_print))
        failed = info["pos_error"] > ground.FAIL_POSITION or info["rot_error_deg"] > ground.FAIL_ROTATION_DEG
        if failed and self.failed_at is None:
            self.failed_at = k
        done = k >= self.steps - 1
        return self._obs(), float(reward) / 20.0, done, info


def completion(failed_at: int | None, steps: int) -> float:
    """The success rule of the lesson (ground.summarize): the share of the clip before the first failure."""
    return 1.0 if failed_at is None else failed_at / steps


# PPO (Schulman et al., arXiv:1707.06347), clipped objective, GAE (Schulman et al., arXiv:1506.02438).
def make_policy(torch):
    nn = torch.nn

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.pi = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 6))
            self.v = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
            self.log_std = nn.Parameter(torch.full((6,), -0.7))
            nn.init.zeros_(self.pi[-1].weight)
            nn.init.zeros_(self.pi[-1].bias)  # start at the retargeted motion: residual 0

        def dist(self, obs):
            return torch.distributions.Normal(self.pi(obs), self.log_std.exp())

    return ActorCritic()


def train(ref: dict, variant: Variant, seed: int, iterations: int = 120, n_envs: int = 8, log_every: int = 10) -> dict:
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    envs = [ResidualEnv(ref, variant.reward) for _ in range(n_envs)]
    steps = envs[0].steps - 1
    net = make_policy(torch)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    gamma, lam, clip, epochs, minibatch = 0.99, 0.95, 0.2, 6, 512
    history = []
    start = time.time()
    for it in range(iterations):
        frac = it / max(iterations - 1, 1)
        if variant.curriculum:  # the helper steps down the schedule in the first 80 % of training, then stays at 0
            idx = min(int(frac / 0.8 * (len(ground.VOC_SCHEDULE) - 1)), len(ground.VOC_SCHEDULE) - 1)
            voc = ground.VOC_SCHEDULE[idx]
        else:
            voc = 0.0
        obs_b, act_b, logp_b, rew_b, val_b, done_b = [], [], [], [], [], []
        comps = []
        for env in envs:
            env.voc_scale = voc
            obs = env.reset()
            for _ in range(steps):
                o = torch.as_tensor(obs)
                with torch.no_grad():
                    dist = net.dist(o)
                    a = dist.sample()
                    logp, v = dist.log_prob(a).sum(), net.v(o)[0]
                obs2, r, done, _ = env.step(a.numpy())
                obs_b.append(obs), act_b.append(a.numpy()), logp_b.append(float(logp))
                rew_b.append(r), val_b.append(float(v)), done_b.append(done)
                obs = obs2
            comps.append(completion(env.failed_at, env.steps))
        # GAE over the batch: each env is one finished episode of `steps` steps.
        rew, val, done = np.array(rew_b), np.array(val_b), np.array(done_b)
        adv = np.zeros_like(rew)
        last = 0.0
        for t in reversed(range(len(rew))):
            next_v = 0.0 if done[t] else val[t + 1]
            delta = rew[t] + gamma * next_v - val[t]
            last = delta + gamma * lam * (0.0 if done[t] else last)
            adv[t] = last
        ret = adv + val
        obs_t = torch.as_tensor(np.array(obs_b))
        act_t, logp_t = torch.as_tensor(np.array(act_b)), torch.as_tensor(np.array(logp_b), dtype=torch.float32)
        adv_t = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), dtype=torch.float32)
        ret_t = torch.as_tensor(ret, dtype=torch.float32)
        n = len(rew)
        for _ in range(epochs):
            for idx in np.array_split(rng.permutation(n), max(1, n // minibatch)):
                dist = net.dist(obs_t[idx])
                ratio = (dist.log_prob(act_t[idx]).sum(-1) - logp_t[idx]).exp()
                pg = -torch.min(ratio * adv_t[idx], ratio.clamp(1 - clip, 1 + clip) * adv_t[idx]).mean()
                vf = ((net.v(obs_t[idx]).squeeze(-1) - ret_t[idx]) ** 2).mean()
                opt.zero_grad()
                (pg + 0.5 * vf).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if it % log_every == 0 or it == iterations - 1:
            history.append({"iteration": it, "voc_scale": voc, "return": float(rew.sum() / n_envs),
                            "completion": float(np.mean(comps)), "seconds": round(time.time() - start, 1)})
    return {"net": net, "history": history, "env_steps": iterations * n_envs * steps,
            "train_seconds": round(time.time() - start, 1)}


def evaluate(ref: dict, policy=None, residual: np.ndarray | None = None) -> dict:
    """Mean action of the policy (or a fixed residual), no helper, each case of EVAL_CASES."""
    import torch

    out = {}
    for case, (friction_scale, mass) in EVAL_CASES.items():
        env = ResidualEnv(ref, "chord", friction_scale, mass)
        obs, info_sum, n = env.reset(), {"cws": 0.0, "keypoint_error": 0.0}, 0
        for _ in range(env.steps - 1):
            if policy is not None:
                with torch.no_grad():
                    a = policy.pi(torch.as_tensor(obs)).numpy()
            else:
                a = residual / RESIDUAL_SCALE
            obs, _, done, info = env.step(a)
            info_sum["cws"] += info["cws"]
            info_sum["keypoint_error"] += info["keypoint_error"]
            n += 1
        c = completion(env.failed_at, env.steps)
        out[case] = {"completion": c, "solved": c > ground.SOLVED_RATIO, "final_position_error_cm": 100 * info["pos_error"],
                     "keypoint_error_cm": 100 * info_sum["keypoint_error"] / n, "cws": info_sum["cws"] / n}
    return out


def _job(args) -> dict:
    ref, name, seed, iterations = args
    result = train(ref, VARIANTS[name], seed, iterations)
    return {"variant": name, "seed": seed, "env_steps": result["env_steps"], "train_seconds": result["train_seconds"],
            "history": result["history"], "eval": evaluate(ref, result["net"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=120)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = ap.parse_args()
    start = time.time()
    ref = load_reference()
    baselines = {"retargeted_only": evaluate(ref, residual=np.zeros(6)),
                 "squeeze_12mm": evaluate(ref, residual=ground.squeeze(0.012))}
    jobs = [(ref, v, s, args.iterations) for v in args.variants for s in range(args.seeds)]
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        runs = pool.map(_job, jobs, chunksize=1)
    summary = {}
    for v in args.variants:
        rs = [r for r in runs if r["variant"] == v]
        summary[v] = {case: {"solved": sum(r["eval"][case]["solved"] for r in rs), "runs": len(rs),
                             "completion_mean": float(np.mean([r["eval"][case]["completion"] for r in rs])),
                             "cws_mean": float(np.mean([r["eval"][case]["cws"] for r in rs]))}
                      for case in EVAL_CASES}
    out = {"variants": {k: dataclasses.asdict(v) for k, v in VARIANTS.items() if k in args.variants},
           "eval_cases": EVAL_CASES, "residual_scale": RESIDUAL_SCALE.tolist(), "weights": ground.WEIGHTS,
           "iterations": args.iterations, "baselines": baselines, "summary": summary, "runs": runs,
           "seconds": round(time.time() - start, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"summary": summary, "baselines": {k: {c: b[c]["solved"] for c in b} for k, b in baselines.items()},
                      "seconds": out["seconds"]}, indent=1))


if __name__ == "__main__":
    main()
