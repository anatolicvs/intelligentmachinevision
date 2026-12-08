"""Two baselines from the same building blocks as epiflow.py (our code).

* FlowBC: behavior cloning with the flow teacher alone (Eq. 15), sampled with Euler steps. It is
  EpiFlow without any value: the comparison isolates what the epigraph value adds.
* IQL: implicit Q-learning (Kostrikov et al. 2022, arXiv 2110.06169): Q_r and V_r as Eq. 30-31, then
  advantage-weighted regression of a deterministic MLP policy, weight min(exp(beta A), w_max).
  Safety enters only through the reward (for the drone: the crash penalty), so IQL is the
  "safety as a reward penalty" baseline.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import torch
from torch import nn

from reinforcement_learning.epiflow.epiflow import (
    Ensemble,
    FlowField,
    OfflineData,
    Scalar,
    ema_,
    euler_sample,
    expectile_loss,
    flow_matching_loss,
    mlp,
)


@dataclass
class BaselineConfig:
    gamma: float = 0.99
    expectile: float = 0.7  # IQL paper value for locomotion
    beta: float = 3.0  # IQL inverse temperature
    w_max: float = 100.0
    ema: float = 0.005
    lr: float = 3e-4
    critic_hidden: tuple = (256, 256)
    actor_hidden: tuple = (512, 512, 512, 512)
    batch: int = 512
    flow_steps: int = 10
    normalize_obs: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["critic_hidden"], d["actor_hidden"] = list(self.critic_hidden), list(self.actor_hidden)
        return d


class _ObsNorm(nn.Module):
    def __init__(self, obs_dim, mean, std, on: bool):
        super().__init__()
        self.on = on
        self.register_buffer("mean", torch.zeros(obs_dim) if mean is None else torch.as_tensor(mean).float())
        self.register_buffer("std", torch.ones(obs_dim) if std is None else torch.as_tensor(std).float().clamp_min(1e-6))

    def forward(self, x):
        return (x - self.mean) / self.std if self.on else x


class FlowBC(nn.Module):
    def __init__(self, obs_dim, act_dim, cfg: BaselineConfig, obs_mean=None, obs_std=None):
        super().__init__()
        self.cfg, self.obs_dim, self.act_dim = cfg, obs_dim, act_dim
        self.norm = _ObsNorm(obs_dim, obs_mean, obs_std, cfg.normalize_obs)
        self.teacher = FlowField(obs_dim, act_dim, cfg.actor_hidden, with_time=True)
        self.opt = torch.optim.Adam(self.teacher.parameters(), lr=cfg.lr)

    def update(self, data: OfflineData, gen) -> dict:
        b = data.sample(self.cfg.batch, gen)
        x, a = self.norm(b["obs"]), b["act"]
        eta = torch.randn(a.shape, device=a.device, generator=gen)
        t = torch.rand(a.shape[0], 1, device=a.device, generator=gen)
        loss = flow_matching_loss(self.teacher, x, a, eta, t)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return {"flow": loss.detach()}

    @torch.no_grad()
    def act(self, x, eta):
        return euler_sample(self.teacher, self.norm(x), eta, self.cfg.flow_steps)


class IQL(nn.Module):
    def __init__(self, obs_dim, act_dim, cfg: BaselineConfig, obs_mean=None, obs_std=None):
        super().__init__()
        self.cfg, self.obs_dim, self.act_dim = cfg, obs_dim, act_dim
        self.norm = _ObsNorm(obs_dim, obs_mean, obs_std, cfg.normalize_obs)
        self.q = Ensemble(obs_dim + act_dim, cfg.critic_hidden, 2)
        self.q_t = copy.deepcopy(self.q).requires_grad_(False)
        self.v = Scalar(obs_dim, cfg.critic_hidden)
        self.pi = mlp(obs_dim, cfg.actor_hidden, act_dim)
        self.opts = {k: torch.optim.Adam(getattr(self, k).parameters(), lr=cfg.lr) for k in ("q", "v", "pi")}

    def _step(self, k, loss):
        self.opts[k].zero_grad(set_to_none=True)
        loss.backward()
        self.opts[k].step()

    def update(self, data: OfflineData, gen) -> dict:
        cfg = self.cfg
        b = data.sample(cfg.batch, gen)
        x, x2, a = self.norm(b["obs"]), self.norm(b["next_obs"]), b["act"]
        with torch.no_grad():
            q_min = self.q_t(x, a).min(0).values
        l_v = expectile_loss(q_min - self.v(x), cfg.expectile)
        self._step("v", l_v)
        with torch.no_grad():
            y = b["rew"] + cfg.gamma * (1.0 - b["terminal"]) * self.v(x2)
        l_q = (self.q(x, a) - y).square().mean()
        self._step("q", l_q)
        ema_(self.q_t, self.q, cfg.ema)
        with torch.no_grad():
            w = torch.exp(cfg.beta * (q_min - self.v(x))).clamp(max=cfg.w_max)
        l_pi = (w * (torch.tanh(self.pi(x)) - a).square().sum(-1)).mean()
        self._step("pi", l_pi)
        return {"q": l_q.detach(), "v": l_v.detach(), "pi": l_pi.detach(), "w_mean": w.mean()}

    @torch.no_grad()
    def act(self, x, eta=None):
        return torch.tanh(self.pi(self.norm(x)))


def train_baseline(kind: str, data: OfflineData, cfg: BaselineConfig, steps: int, seed: int, obs_stats=None,
                   log_every: int = 5000, log=print):
    torch.manual_seed(seed)
    dev = data.obs.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    mean, std = obs_stats if obs_stats is not None else (None, None)
    cls = {"bc": FlowBC, "iql": IQL}[kind]
    model = cls(data.obs.shape[1], data.act.shape[1], cfg, mean, std).to(dev)
    for step in range(steps):
        info = model.update(data, gen)
        if log_every and (step % log_every == 0 or step == steps - 1):
            log({"step": step, **{k: round(float(v), 5) for k, v in info.items()}})
    return model
