"""Held-out evaluation of the offline policies with the protocol of integrations/drone_mujoco/rl/evaluate.py.

That file (owned by the drone RL lesson, read only here) fixed the protocol "heldout_v1" before any
policy was trained: 256 episodes, track i = gate_layout("random", rotated, 10_000_000 + i), condition
seed 20_000_000 + i, noise seed 30_000_000 + shard. This module does not copy the protocol: each worker
process imports rl/evaluate.py, swaps its policy factory make_policy for one that loads our checkpoint,
and calls its run_shard and summarize unchanged. The offline data sets use other seeds (scripted.py:
60_000_000 and up; rl/dataset.py: 50_000_000 and up), so no held-out track is in the training data.

Deterministic action: eta = 0 for the flow policies, as the protocol asks for the PPO mean.

Method "epiflow_qs_filter" (lesson section 9.4): the EpiFlow action for eta = 0 if Q_s(x, a) >= 0. Else
the action with the highest Q_s among the actor actions for eta = 0 and 16 fixed noise vectors (seed 0).
We fixed this rule on Boat, before any held-out result of a drone EpiFlow run.

Method "epiflow_teacher" (a diagnostic): the flow teacher inside the EpiFlow checkpoint, 10 Euler steps
from eta = 0, as flow BC. It separates a bad teacher from a bad one-step actor.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import time


def load_policy(method: str, ckpt_path: str):
    """Checkpoint -> act(obs: (n, 46) float array) -> (n, 4) array."""
    import numpy as np
    import torch

    torch.set_num_threads(1)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if method in ("epiflow", "epiflow_qs_filter"):
        from reinforcement_learning.epiflow.epiflow import load_checkpoint

        agent = load_checkpoint(ck, "cpu")
        gen = torch.Generator().manual_seed(0)
        etas = torch.cat([torch.zeros(1, agent.act_dim), torch.randn(16, agent.act_dim, generator=gen)])

        @torch.no_grad()
        def act(obs):
            x = torch.as_tensor(np.asarray(obs, dtype=np.float32))
            a = agent.act(x, torch.zeros(len(x), agent.act_dim))
            if method == "epiflow":
                return a.numpy()
            bad = agent.q_s(agent.norm(x), a).min(0).values.reshape(-1) < 0
            if bad.any():
                n, k = int(bad.sum()), len(etas)
                xr = x[bad].repeat_interleave(k, 0)
                cand = agent.act(xr, etas.repeat(n, 1))
                q = agent.q_s(agent.norm(xr), cand).min(0).values.reshape(n, k)
                a[bad] = cand.reshape(n, k, -1)[torch.arange(n), q.argmax(1)]
            return a.numpy()

        return act
    if method == "epiflow_teacher":
        from reinforcement_learning.epiflow.epiflow import euler_sample, load_checkpoint

        agent = load_checkpoint(ck, "cpu")

        @torch.no_grad()
        def act(obs):
            x = agent.norm(torch.as_tensor(np.asarray(obs, dtype=np.float32)))
            return euler_sample(agent.teacher, x, torch.zeros(len(x), agent.act_dim), agent.cfg.flow_steps).clamp(-1, 1).numpy()

        return act
    from integrations.drone_mujoco.safe_offline.run import build_baseline

    model = build_baseline(ck)

    def act(obs):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        with torch.no_grad():
            return model.act(x, torch.zeros(len(x), model.act_dim)).clamp(-1, 1).numpy()

    return act


def _shard(args):
    method, ckpt, protocol, shard = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from integrations.drone_mujoco.rl import evaluate as E

    act = load_policy(method, ckpt)
    E.make_policy = lambda spec, n: (act, (lambda idx=None: None))
    return E.run_shard((f"{method}:{ckpt}", protocol, shard))


def evaluate(method: str, ckpt: str, procs: int, protocol: dict | None = None) -> dict:
    from integrations.drone_mujoco.rl import evaluate as E

    proto = protocol or E.PROTOCOL
    n_shards = math.ceil(proto["n_episodes"] / proto["shard_size"])
    t0 = time.time()
    jobs = [(method, ckpt, proto, s) for s in range(n_shards)]
    with mp.get_context("spawn").Pool(min(procs, n_shards)) as pool:
        shards = pool.map(_shard, jobs)
    records = [r for s in shards for r in s]
    return {"method": method, "checkpoint": os.path.basename(ckpt), "protocol": proto,
            "summary": E.summarize(records), "episodes": records, "wall_s": round(time.time() - t0, 1),
            "processes": min(procs, n_shards)}
