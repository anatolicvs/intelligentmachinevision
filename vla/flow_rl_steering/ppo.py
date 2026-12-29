# SPDX-License-Identifier: Apache-2.0
"""Gaussian PPO for one decision per action chunk (Schulman et al. 2017, arXiv 1707.06347).

The policy samples u ~ N(mu(o), diag(sigma^2)). The environment receives clip(u, -1, 1); the adapter in
steering.py scales it to a residual or to a start noise. The log-probability is the one of u (before the clip).
Advantages: GAE (Schulman et al. 2015, arXiv 1506.02438),
    delta_k = r_k + gamma (1 - done_k) V(o_{k+1}) - V(o_k),     A_k = delta_k + gamma lambda (1 - done_k) A_{k+1}
Loss: the PPO-clip loss of vla/rl_post_training/algorithms.py (`ppo_loss`). On-policy samples give importance
weight 1 there, so it is the plain clipped objective. Value loss: squared error to A + V.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn

from vla.rl_post_training.algorithms import ppo_loss


@dataclasses.dataclass(frozen=True)
class PPOConfig:
    hidden: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 10
    minibatch: int = 256
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    init_log_std: float = -0.7


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: PPOConfig):
        super().__init__()
        h = cfg.hidden
        self.mu = nn.Sequential(nn.Linear(obs_dim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, act_dim))
        self.v = nn.Sequential(nn.Linear(obs_dim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
        self.log_std = nn.Parameter(torch.full((act_dim,), cfg.init_log_std))
        nn.init.zeros_(self.mu[-1].weight)   # the first policy has mean 0: no residual, or the noise of the base
        nn.init.zeros_(self.mu[-1].bias)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.mu(obs), self.log_std.exp().expand(obs.shape[0], -1))

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        """Returns (u, log-prob of u, V(o)). The caller clips u to [-1, 1] for the environment."""
        d = self.dist(obs)
        u = d.mean if deterministic else d.sample()
        return u, d.log_prob(u).sum(-1), self.v(obs).squeeze(-1)


def gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, last_value: np.ndarray,
        gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Advantages and returns for arrays (T, B); `dones[k]` ends the episode after step k."""
    T = len(rewards)
    adv = np.zeros_like(rewards)
    nxt = np.zeros_like(last_value)
    for k in reversed(range(T)):
        next_v = last_value if k == T - 1 else values[k + 1]
        live = 1.0 - dones[k]
        delta = rewards[k] + gamma * live * next_v - values[k]
        nxt = delta + gamma * lam * live * nxt
        adv[k] = nxt
    return adv, adv + values


def update(net: ActorCritic, opt: torch.optim.Optimizer, batch: dict, cfg: PPOConfig, rng: np.random.Generator) -> dict:
    """PPO epochs over one batch of on-policy samples (flattened). Returns the mean statistics."""
    n = len(batch["obs"])
    adv = batch["adv"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = []
    for _ in range(cfg.epochs):
        for idx in np.array_split(rng.permutation(n), max(1, n // cfg.minibatch)):
            i = torch.as_tensor(idx, device=batch["obs"].device)
            d = net.dist(batch["obs"][i])
            logp = d.log_prob(batch["u"][i]).sum(-1, keepdim=True)
            old = batch["logp"][i].unsqueeze(-1)
            pg, st = ppo_loss(logp, old, old, adv[i], cfg.clip, is_clip=1.0)
            vf = ((net.v(batch["obs"][i]).squeeze(-1) - batch["ret"][i]) ** 2).mean()
            opt.zero_grad()
            (pg + cfg.value_coef * vf).backward()
            grad_norm = nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            opt.step()
            stats.append({"policy_loss": float(pg), "value_loss": float(vf), "approx_kl": st["approx_kl"],
                          "clip_frac": st["clip_frac"], "grad_norm": float(grad_norm),
                          "entropy": float(d.entropy().sum(-1).mean())})
    out = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
    out["learning_rate"] = opt.param_groups[0]["lr"]
    return out
