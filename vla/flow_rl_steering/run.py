# SPDX-License-Identifier: Apache-2.0
"""Stage 2: one RL run on the frozen base. Method x variant x seed, a fixed budget of environment steps.

    python -m vla.flow_rl_steering.run --base OUT/base.pt --method dsrl_sac --variant blocked --seed 0 \
        --out OUT/runs/blocked/dsrl_sac/seed0.json

Methods (action space x learner):
    res_ppo    residual a = clip(a_base + beta y), PPO          res_sac    the same residual, SAC
    noise_ppo  noise w = b y, PPO                               dsrl_sac   noise w = b y, SAC (DSRL-SAC)
The budget counts executed control steps, base rollouts of the SAC warm-up included.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pathlib
import time

import numpy as np
import torch

from . import flow_policy, ppo, sac, tb
from .env import HALF_Y
from .steering import SteeredBatch, evaluate

METHODS = {"res_ppo": ("residual", "ppo"), "noise_ppo": ("noise", "ppo"),
           "dsrl_sac": ("noise", "sac"), "res_sac": ("residual", "sac")}
DEFAULT_BOUND = {"residual": 0.5, "noise": 1.5}   # beta; b (DSRL uses b = 1.5 on Robomimic Lift, Can, Square)


def _eval(base, variant, kind, bound, act_fn, episodes, device, seed):
    r = evaluate(base, variant, act_fn, kind, bound, episodes, device, seed=seed)
    return {k: r[k] for k in ("episodes", "successes", "success", "collision", "timeout", "mean_length")}


def train_ppo(base, args, kind, device, log):
    cfg = ppo.PPOConfig(minibatch=args.ppo_minibatch,
                        init_log_std=math.log(args.init_std if args.init_std else
                                              (1.0 / args.bound if kind == "noise" else 0.5)))
    log.hparams(cfg)
    sb = SteeredBatch(base, args.variant, args.ppo_envs, kind, args.bound, args.seed, device)
    net = ppo.ActorCritic(sb.rl_obs_dim, sb.D, cfg).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    rng = np.random.default_rng(args.seed)
    act = lambda o: net.act(o, deterministic=True)[0].clamp(-1.0, 1.0)  # noqa: E731
    o = sb.reset()
    steps, next_eval, it = 0, 0, 0
    while steps < args.budget:
        if steps >= next_eval:
            log.eval(steps, _eval(base, args.variant, kind, args.bound, act, args.curve_episodes, device, args.seed))
            next_eval += args.eval_every
        buf = {k: [] for k in ("obs", "u", "logp", "v", "r", "done")}
        for _ in range(args.ppo_rollout):
            with torch.no_grad():
                u, logp, v = net.act(o)
            o2, r, done, res = sb.step(u.clamp(-1.0, 1.0))
            for k, x in zip(buf, (o, u, logp, v, r, done)):
                buf[k].append(x)
            steps += int(res.steps.sum())
            log.episodes(res)
            o = o2
        with torch.no_grad():
            last_v = net.v(o).squeeze(-1).cpu().numpy()
        v_np = torch.stack(buf["v"]).cpu().numpy()
        adv, ret = ppo.gae(np.array(buf["r"]), v_np, np.array(buf["done"], dtype=float), last_v, cfg.gamma, cfg.lam)
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device).reshape(-1)  # noqa: E731
        batch = {"obs": torch.cat(buf["obs"]), "u": torch.cat(buf["u"]), "logp": torch.cat(buf["logp"]),
                 "adv": t(adv), "ret": t(ret)}
        stats = ppo.update(net, opt, batch, cfg, rng)
        it += 1
        log.train(steps, {**stats, "std": float(net.log_std.exp().mean())})
    return act, dataclasses.asdict(cfg), net


def train_sac(base, args, kind, device, log):
    cfg = sac.SACConfig(hidden=args.sac_hidden, batch=args.sac_batch, buffer=min(args.budget, 1_000_000))
    log.hparams(cfg)
    sb = SteeredBatch(base, args.variant, args.sac_envs, kind, args.bound, args.seed, device)
    agent = sac.SAC(sb.rl_obs_dim, sb.D, cfg, device)
    replay = sac.Replay(sb.rl_obs_dim, sb.D, cfg.buffer, device)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    act = lambda o: agent.actor(o, deterministic=True)[0]  # noqa: E731
    o = sb.reset()
    steps, next_eval, updates = 0, 0, 0
    acc = []
    while steps < args.budget:
        if steps >= next_eval:
            log.eval(steps, _eval(base, args.variant, kind, args.bound, act, args.curve_episodes, device, args.seed))
            next_eval += args.eval_every
        warm = steps < args.warmup
        with torch.no_grad():
            if warm and kind == "noise":   # the base policy: w ~ N(0, I), stored as y = w / b inside the box
                y = (torch.randn(len(o), sb.D, generator=gen, device=device) / args.bound).clamp(-1.0, 1.0)
            elif warm:                     # the base policy: no residual
                y = torch.zeros(len(o), sb.D, device=device)
            else:
                y, _ = agent.actor(o)
        o2, r, done, res = sb.step(y)
        replay.add(o, y, torch.as_tensor(r, dtype=torch.float32, device=device), o2,
                   torch.as_tensor(done, dtype=torch.float32, device=device))
        steps += int(res.steps.sum())
        log.episodes(res)
        o = o2
        if not warm:
            for _ in range(args.sac_updates):
                acc.append(agent.update(*replay.sample(cfg.batch, gen)))
                updates += 1
            if len(acc) >= 200:
                log.train(steps, {**{k: float(torch.stack([a[k] for a in acc]).mean()) for k in acc[0]},
                                  "learning_rate": cfg.lr, "gradient_updates": updates})
                acc = []
    log.extra["gradient_updates"] = updates
    return act, dataclasses.asdict(cfg), agent.actor


def module_obs_dim(module) -> int:
    return next(m for m in module.modules() if isinstance(m, torch.nn.Linear)).in_features


def load_policy(path, device: str):
    """A saved RL policy as act(rl_obs) -> y in [-1, 1]^D (deterministic), with its kind and bound."""
    blob = torch.load(path, map_location=device, weights_only=False)
    D = blob["act_dim"]
    if blob["method"].endswith("ppo"):
        net = ppo.ActorCritic(blob["obs_dim"], D, ppo.PPOConfig(**blob["config"])).to(device)
        net.load_state_dict(blob["state"])
        act = lambda o: net.act(o, deterministic=True)[0].clamp(-1.0, 1.0)  # noqa: E731
    else:
        net = sac.Actor(blob["obs_dim"], D, sac.SACConfig(**blob["config"])).to(device)
        net.load_state_dict(blob["state"])
        act = lambda o: net(o, deterministic=True)[0]  # noqa: E731
    return act, blob["kind"], blob["bound"]


class Log:
    """The JSON record of a run and its TensorBoard events (tb.py)."""

    def __init__(self, writer=None, args=None):
        self.curve, self.train_log, self.extra = [], [], {}
        self.n_ep = self.n_succ = self.total_steps = 0
        self.start = time.time()
        self.tb, self.args = writer, args

    def hparams(self, cfg):
        if self.tb is not None:
            self.tb.add_text("config", "```\n" + json.dumps({"args": {k: str(v) for k, v in vars(self.args).items()},
                                                              "learner": dataclasses.asdict(cfg)}, indent=1)
                             + "\n```", 0)

    def eval(self, steps, r):
        r = {"env_steps": int(steps), "seconds": round(time.time() - self.start, 1), "train_episodes": self.n_ep,
             "train_success": self.n_succ / max(self.n_ep, 1), **r}
        self.curve.append(r)
        if self.tb is not None:
            for k in ("success", "collision", "timeout", "mean_length"):
                self.tb.add_scalar(f"eval/{k}", r[k], steps)
            self.tb.add_scalar("train/episode_success", r["train_success"], steps)
            self.tb.flush()
        print(f"[run] {steps:>8d} steps  eval success {r['success']:.3f}  ({r['seconds']} s)", flush=True)

    def episodes(self, res):
        self.total_steps += int(res.steps.sum())
        ended = res.done & (res.steps > 0)
        self.n_ep += int(ended.sum())
        self.n_succ += int(res.success.sum())
        self.return_sum = getattr(self, "return_sum", 0.0) + float(res.reward.sum())

    def train(self, steps, stats):
        self.train_log.append({"env_steps": int(steps), **stats})
        if self.tb is not None:
            for k, v in stats.items():
                self.tb.add_scalar(f"loss/{k}" if "loss" in k else f"train/{k}", v, steps)
            seconds = max(time.time() - self.start, 1e-9)
            self.tb.add_scalar("perf/env_steps_per_second", self.total_steps / seconds, steps)
            self.tb.add_scalar("perf/gpu_memory_max_allocated_gib", tb.gpu_memory_gib(), steps)
            self.tb.add_scalar("train/return_per_episode", self.return_sum / max(self.n_ep, 1), steps)
        if torch.cuda.is_available() and self.args is not None:   # live peak for the memory plan of sweep.py
            self.args.out.with_suffix(".mem").write_text(f"{torch.cuda.max_memory_reserved() / 2**30:.3f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=pathlib.Path, required=True)
    ap.add_argument("--method", choices=list(METHODS), required=True)
    ap.add_argument("--variant", choices=["nominal", "blocked"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--bound", type=float, default=None, help="beta (residual) or b (noise); default 0.5 or 1.5")
    ap.add_argument("--budget", type=int, default=2_000_000, help="control steps of training")
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--curve-episodes", type=int, default=200)
    ap.add_argument("--final-episodes", type=int, default=1000)
    ap.add_argument("--ppo-envs", type=int, default=1024)
    ap.add_argument("--ppo-rollout", type=int, default=4, help="decisions per copy and PPO iteration")
    ap.add_argument("--ppo-minibatch", type=int, default=1024)
    ap.add_argument("--init-std", type=float, default=None, help="PPO start std of y; default 1/b or 0.5")
    ap.add_argument("--sac-envs", type=int, default=256)
    ap.add_argument("--sac-updates", type=int, default=8, help="gradient steps after each batched decision")
    ap.add_argument("--sac-batch", type=int, default=8192)
    ap.add_argument("--sac-hidden", type=int, default=2048)
    ap.add_argument("--warmup", type=int, default=50_000, help="SAC: control steps of base rollouts first")
    ap.add_argument("--half-y", type=float, default=None, help="override the box half height of the variant")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if args.half_y is not None:
        HALF_Y[args.variant] = args.half_y
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kind, learner = METHODS[args.method]
    args.bound = DEFAULT_BOUND[kind] if args.bound is None else args.bound
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True     # TF32 tensor cores for the large matrix products
    base = flow_policy.load(args.base, args.device)
    name = f"{args.base.parent.name}_{args.out.parent.name}_{args.variant}_seed{args.seed}"
    log = Log(tb.writer(args.out.parent, name), args)
    act, cfg, module = (train_ppo if learner == "ppo" else train_sac)(base, args, kind, args.device, log)
    train_seconds = round(time.time() - log.start, 1)
    log.extra["env_steps_per_second"] = round(log.total_steps / max(train_seconds, 1e-9), 1)
    log.extra["env_steps"] = log.total_steps
    log.extra["gpu_memory_max_allocated_gib"] = round(tb.gpu_memory_gib(), 3)
    if torch.cuda.is_available():
        log.extra["gpu_memory_max_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    with torch.no_grad():
        final = _eval(base, args.variant, kind, args.bound, act, args.final_episodes, args.device, args.seed)
    log.eval(args.budget, final)
    log.tb.close()
    out = {"method": args.method, "kind": kind, "learner": learner, "variant": args.variant, "seed": args.seed,
           "bound": args.bound, "budget": args.budget, "final": final, "curve": log.curve, "train": log.train_log,
           "train_seconds": train_seconds, "config": cfg, "args": {k: str(v) for k, v in vars(args).items()},
           "device": torch.cuda.get_device_name() if "cuda" in args.device else "cpu",
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""), **log.extra}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out))
    torch.save({"method": args.method, "kind": kind, "bound": args.bound, "obs_dim": module_obs_dim(module),
                "act_dim": base.cfg.dim,
                "config": cfg, "state": module.state_dict()}, args.out.with_suffix(".pt"))
    print(f"[run] done {args.method} {args.variant} seed {args.seed}: final {final['success']:.3f}, "
          f"{train_seconds} s", flush=True)


if __name__ == "__main__":
    main()
