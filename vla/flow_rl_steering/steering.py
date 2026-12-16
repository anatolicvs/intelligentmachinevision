# SPDX-License-Identifier: Apache-2.0
"""The two action spaces of RL on a frozen base policy, at one decision per chunk.

The RL policy outputs y in [-1, 1]^D (D = H x 2). The adapter turns y into the executed chunk:

    residual:  a = clip(a_base + beta y, -1, 1),  a_base = Phi(s, w), w ~ N(0, I)   (the RL observation holds a_base)
    noise:     a = Phi(s, b y)                                                       (DSRL: w = b y in [-b, b]^D)

With noise steering every executed chunk lies in the image Phi(s, [-b, b]^D) of the frozen sampler.
A residual can leave that image by up to beta in each component.
RL observation: (x, y, vx, vy, goal x, goal y, t / MAX_STEPS), and a_base for the residual. The time share makes
the time limit part of the state, so the end of an episode is a true terminal state for both learners.
"""
from __future__ import annotations

import numpy as np
import torch

from .env import MAX_STEPS, OBS_DIM, NavBatch
from .flow_policy import FlowPolicy

EVAL_SEED = 10_000_000   # evaluation episode i uses seed EVAL_SEED + i in every method: paired comparisons


class SteeredBatch:
    """A batch of scenes driven through one adapter. Finished copies restart with fresh seeds (training)."""

    def __init__(self, base: FlowPolicy, variant: str, n_envs: int, kind: str, bound: float, seed: int,
                 device: str):
        assert kind in ("residual", "noise", "base")
        self.base, self.kind, self.bound, self.device = base, kind, bound, device
        self.env = NavBatch(n_envs, variant)
        self.H, self.D = base.cfg.horizon, base.cfg.dim
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.a_base = None

    @property
    def rl_obs_dim(self) -> int:
        return OBS_DIM + 1 + (self.D if self.kind == "residual" else 0)

    def _tensor(self, x) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

    def observe(self, obs: np.ndarray) -> torch.Tensor:
        """RL observation; for the residual it also draws the base chunk of this decision."""
        s = self._tensor(obs)
        tau = self._tensor(self.env.t / MAX_STEPS)[:, None]
        if self.kind == "noise":
            return torch.cat((s, tau), dim=1)
        w = torch.randn(len(s), self.D, generator=self.gen, device=self.device)
        self.a_base = self.base.phi(s, w)
        return torch.cat((s, tau, self.a_base), dim=1)

    def reset(self, seeds=None) -> torch.Tensor:
        seeds = self.rng.integers(0, 2**31, size=self.env.batch) if seeds is None else seeds
        self.obs = self.env.reset(seeds)
        return self.observe(self.obs)

    @torch.no_grad()
    def chunk(self, y: torch.Tensor) -> torch.Tensor:
        """Executed chunk (B, D) for the RL output y in [-1, 1]^D."""
        if self.kind == "noise":
            return self.base.phi(self._tensor(self.obs), self.bound * y)
        if self.kind == "residual":
            return (self.a_base + self.bound * y).clamp(-1.0, 1.0)
        return self.a_base  # "base": y is ignored

    def step(self, y: torch.Tensor, auto_reset: bool = True):
        """Executes the chunk. Returns (next RL observation, reward, done, ChunkResult). Done copies restart."""
        a = self.chunk(y).cpu().numpy().reshape(-1, self.H, 2)
        res = self.env.step_chunk(a)
        if auto_reset and res.done.any():
            idx = np.flatnonzero(res.done)
            self.env.reset(self.rng.integers(0, 2**31, size=len(idx)), which=idx)
        self.obs = self.env.observe()
        return self.observe(self.obs), res.reward, res.done, res


@torch.no_grad()
def evaluate(base: FlowPolicy, variant: str, act_fn, kind: str, bound: float, episodes: int, device: str,
             batch: int = 1000, seed: int = 0, keep_paths: int = 0) -> dict:
    """Success, contact and length on the episodes EVAL_SEED + i. act_fn(rl_obs) -> y in [-1, 1]^D (deterministic).

    For kind "base" act_fn is unused and the chunk is Phi(s, w), w ~ N(0, I) (the base policy itself).
    """
    succ, coll, length, paths = [], [], [], []
    for first in range(0, episodes, batch):
        n = min(batch, episodes - first)
        sb = SteeredBatch(base, variant, n, "residual" if kind == "base" else kind, bound, seed + first, device)
        o = sb.reset(EVAL_SEED + first + np.arange(n))
        s, c = np.zeros(n, bool), np.zeros(n, bool)
        traj = [sb.env.positions()[None]]
        while not sb.env.done.all():
            y = torch.zeros(n, sb.D, device=device) if kind == "base" else act_fn(o)
            o, _, _, res = sb.step(y, auto_reset=False)
            s |= res.success
            c |= res.collision
            traj.append(res.path.transpose(1, 0, 2))
        succ.append(s), coll.append(c), length.append(sb.env.t.copy())
        if len(paths) < keep_paths:
            paths.extend(np.concatenate(traj, axis=0).transpose(1, 0, 2)[: keep_paths - len(paths)].tolist())
    succ, coll, length = np.concatenate(succ), np.concatenate(coll), np.concatenate(length)
    out = {"episodes": int(episodes), "successes": int(succ.sum()), "success": float(succ.mean()),
           "collision": float(coll.mean()), "timeout": float((~succ & ~coll).mean()),
           "mean_length": float(length.mean())}
    if keep_paths:
        out["paths"] = paths
    return out
