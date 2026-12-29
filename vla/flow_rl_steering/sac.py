# SPDX-License-Identifier: Apache-2.0
"""Soft actor-critic (Haarnoja et al. 2018, arXiv 1801.01290) with the settings that DSRL reports.

DSRL-SAC (Wagenmaker et al. 2025, arXiv 2506.15799, Sec. 5 and App. C) applies SAC directly to the latent-action MDP.
Settings taken from its Table 4: learning rate 3e-4, Tanh activations, target entropy 0, tau 0.005, 3 layers,
2 critics; from its App. B: layer norm on all but the last layer, layers up to 2048 wide, UTD of at least 20.
Ours: width 2048 (as DSRL on Robomimic Lift, Can, Square), batch 8192 (DSRL: 256). run.py sets the number of
gradient steps after each batched decision.

Actor: u = mu(o) + sigma(o) eps, y = tanh(u) in (-1, 1); the adapter scales y to the box. Change of variables:
    log pi(y | o) = log N(u; mu, sigma) - sum_i log(1 - tanh(u_i)^2)
Critic target:  y_Q = r + gamma (1 - done) (min_j Qbar_j(o', y') - alpha log pi(y' | o')),  y' ~ pi(. | o')
Actor loss:     alpha log pi(y | o) - min_j Q_j(o, y);    temperature loss: -log alpha (log pi + H_target)
"""
from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclasses.dataclass(frozen=True)
class SACConfig:
    hidden: int = 2048
    layers: int = 3
    lr: float = 3e-4
    batch: int = 8192
    gamma: float = 0.99
    tau: float = 0.005
    target_entropy: float = 0.0
    init_alpha: float = 0.1
    buffer: int = 1_000_000


def mlp(n_in: int, n_out: int, hidden: int, layers: int) -> nn.Sequential:
    mods, width = [], n_in
    for _ in range(layers):
        mods += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.Tanh()]
        width = hidden
    mods.append(nn.Linear(width, n_out))
    return nn.Sequential(*mods)


LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: SACConfig):
        super().__init__()
        self.body = mlp(obs_dim, 2 * act_dim, cfg.hidden, cfg.layers)

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        """Returns (y, log pi(y | o)) with y in (-1, 1)."""
        mu, log_std = self.body(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        u = mu if deterministic else mu + log_std.exp() * torch.randn_like(mu)
        return torch.tanh(u), tanh_gaussian_log_prob(u, mu, log_std)


def tanh_gaussian_log_prob(u: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """log density of y = tanh(u), u ~ N(mu, exp(log_std)^2), summed over the last axis.

    log(1 - tanh(u)^2) = 2 (log 2 - u - softplus(-2u)), the stable form.
    """
    normal = -0.5 * ((u - mu) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
    jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
    return (normal - jac).sum(-1)


class Critic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: SACConfig):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, cfg.hidden, cfg.layers)
        self.q2 = mlp(obs_dim + act_dim, 1, cfg.hidden, cfg.layers)

    def forward(self, obs, act):
        x = torch.cat((obs, act), dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class Replay:
    """A ring buffer on the device of the learner."""

    def __init__(self, obs_dim: int, act_dim: int, size: int, device: str):
        self.o = torch.zeros(size, obs_dim, device=device)
        self.a = torch.zeros(size, act_dim, device=device)
        self.r = torch.zeros(size, device=device)
        self.o2 = torch.zeros(size, obs_dim, device=device)
        self.d = torch.zeros(size, device=device)
        self.size, self.n, self.i = size, 0, 0

    def add(self, o, a, r, o2, d) -> None:
        idx = (self.i + torch.arange(len(o), device=self.o.device)) % self.size
        self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx] = o, a, r, o2, d
        self.i = (self.i + len(o)) % self.size
        self.n = min(self.n + len(o), self.size)

    def sample(self, batch: int, gen: torch.Generator) -> tuple:
        idx = torch.randint(0, self.n, (batch,), device=self.o.device, generator=gen)
        return self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx]


class SAC:
    def __init__(self, obs_dim: int, act_dim: int, cfg: SACConfig, device: str):
        self.cfg = cfg
        self.actor = Actor(obs_dim, act_dim, cfg).to(device)
        self.critic = Critic(obs_dim, act_dim, cfg).to(device)
        self.target = copy.deepcopy(self.critic)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(cfg.init_alpha), device=device, requires_grad=True)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr)

    def critic_target(self, r, o2, d) -> torch.Tensor:
        with torch.no_grad():
            y2, logp2 = self.actor(o2)
            q1, q2 = self.target(o2, y2)
            return r + self.cfg.gamma * (1.0 - d) * (torch.min(q1, q2) - self.log_alpha.exp() * logp2)

    def update(self, o, a, r, o2, d) -> dict:
        y = self.critic_target(r, o2, d)
        q1, q2 = self.critic(o, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad()
        critic_loss.backward()
        critic_grad = nn.utils.clip_grad_norm_(self.critic.parameters(), float("inf"))   # norm only, no clipping
        self.opt_critic.step()

        act, logp = self.actor(o)
        q1p, q2p = self.critic(o, act)
        alpha = self.log_alpha.exp().detach()
        actor_loss = (alpha * logp - torch.min(q1p, q2p)).mean()
        self.opt_actor.zero_grad()
        actor_loss.backward()
        actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(), float("inf"))
        self.opt_actor.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.cfg.target_entropy)).mean()
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.target.parameters()):
                pt.lerp_(p, self.cfg.tau)
        return {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(), "alpha": alpha,
                "alpha_loss": alpha_loss.detach(), "entropy": -logp.detach().mean(), "q_mean": q1.detach().mean(),
                "critic_grad_norm": critic_grad.detach(), "actor_grad_norm": actor_grad.detach()}


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()
