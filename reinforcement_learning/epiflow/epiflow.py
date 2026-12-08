"""EpiFlow in PyTorch, written from the equations of the paper (arXiv 2602.08054).

M. Tayal, M. Tayal, R. Prakash, "EpiFlow: Bridging Safety and Performance in Offline Reinforcement
Learning via Epigraph-Guided Flow Matching", NeurIPS 2026. Equation numbers below are those of the
arXiv LaTeX source. No line of the upstream code (which has no license) is in this file.

Algorithm 1 (epigraph feasibility value function), one gradient step on each network:
    Q_r(x,a)    <- r(x) + gamma V_r(x')                                  Eq. 30
    V_r(x)      <- tau-expectile of Q_r(x,a)                             Eq. 31
    Q_s(x,a)    <- min{ l(x), gamma V_s(x') }                            Eq. 32
    V_s(x)      <- tau-expectile of Q_s(x,a)                             Eq. 33
    Q_hat(x,z,a)<- min{ l(x), gamma V_hat(x', z') },  z' = (z - r)/gamma Eq. 4, 8, 9
    V_hat(x,z)  <- tau-expectile of Q_hat + lambda max(0, V_hat - min{V_r - z, V_s})   Eq. 10-12
Algorithm 2 (policy synthesis):
    z*(x)  = sup{ z : V_hat(x,z) >= 0 } by bisection                    Eq. 13
    flow teacher v_zeta: || v(x, eta_t, t) - (a - eta) ||^2              Eq. 15
    one-step actor mu_omega: -Q_hat(x, z*(x), mu(x,eta)) + alpha || mu - mu_zeta ||^2   Eq. 16-17

Two choices that the paper leaves open are options here, with the paper's form as default:
* `safety_target="paper"` uses min{l, gamma V'} (Eq. 8, 32). "discounted_hj" uses the discounted
  safety Bellman equation of Fisac et al. 2019 (ICRA, arXiv 1905.07893): (1-gamma) l + gamma min{l, V'}.
* `normalize_q=True` divides the Q term of the actor loss by the batch mean of |Q|, as in Flow
  Q-Learning (Park et al. 2025, arXiv 2502.02538), so alpha keeps its meaning across reward scales.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn


# ----------------------------------------------------------------------------------------------
# Losses and small pieces (each one has a unit test)
# ----------------------------------------------------------------------------------------------
def expectile_loss(u: torch.Tensor, tau: float) -> torch.Tensor:
    """L^tau(u) = |tau - 1(u < 0)| u^2, averaged (paper Sec. 3.1 and Appendix A.5, Eq. 34)."""
    weight = torch.where(u < 0, 1.0 - tau, tau)
    return (weight * u.square()).mean()


def next_z(z: torch.Tensor, r: torch.Tensor, gamma: float) -> torch.Tensor:
    """Epigraph variable update z' = (z - r) / gamma (Eq. 4)."""
    return (z - r) / gamma


def safety_target(l_x: torch.Tensor, v_next: torch.Tensor, gamma: float, kind: str = "paper") -> torch.Tensor:
    """Bootstrapped safety target from l(x) and a value at the successor."""
    if kind == "paper":  # Eq. 8 and Eq. 32
        return torch.minimum(l_x, gamma * v_next)
    if kind == "discounted_hj":  # Fisac et al. 2019, Eq. 7
        return (1.0 - gamma) * l_x + gamma * torch.minimum(l_x, v_next)
    raise ValueError(kind)


def epigraph_q_target(l_x, r, z, v_hat_next, terminal, gamma: float, kind: str = "paper"):
    """Target of Q_hat(x,z,a) (Eq. 8). At a true terminal the return from x is r(x) alone (Eq. 3)."""
    boot = safety_target(l_x, v_hat_next, gamma, kind)
    at_end = torch.minimum(l_x, r - z)
    return torch.where(terminal > 0.5, at_end, boot)


@torch.no_grad()
def bisection(value_fn, x: torch.Tensor, z_min: float, z_max: float, steps: int = 20) -> torch.Tensor:
    """z*(x) = sup{z in [z_min, z_max] : V(x, z) >= 0} for V non-increasing in z (Eq. 13).

    If V(x, z_max) >= 0 the answer is z_max. If V(x, z_min) < 0 the answer clamps to z_min
    (the paper: "the policy acts to recover safety rather than declining to act").
    Returns shape (batch, 1).
    """
    b = x.shape[0]
    lo = torch.full((b, 1), float(z_min), device=x.device, dtype=x.dtype)
    hi = torch.full((b, 1), float(z_max), device=x.device, dtype=x.dtype)
    top = value_fn(x, hi).reshape(b, 1) >= 0
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        ok = value_fn(x, mid).reshape(b, 1) >= 0
        lo = torch.where(ok, mid, lo)
        hi = torch.where(ok, hi, mid)
    return torch.where(top, hi, lo)


def mlp(inp: int, hidden, out: int, act=nn.ReLU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class Ensemble(nn.Module):
    """n independent scalar heads on the same input; forward returns shape (n, batch)."""

    def __init__(self, inp: int, hidden, n: int = 2, layer_norm: bool = False):
        super().__init__()
        self.nets = nn.ModuleList([mlp(inp, hidden, 1, layer_norm=layer_norm) for _ in range(n)])

    def forward(self, *parts: torch.Tensor) -> torch.Tensor:
        h = torch.cat(parts, dim=-1)
        return torch.stack([net(h).squeeze(-1) for net in self.nets])


class Scalar(nn.Module):
    def __init__(self, inp: int, hidden, layer_norm: bool = False):
        super().__init__()
        self.net = mlp(inp, hidden, 1, layer_norm=layer_norm)

    def forward(self, *parts: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat(parts, dim=-1)).squeeze(-1)


class FlowField(nn.Module):
    """Velocity field v(x, a_t, t) of the flow teacher, or the one-step actor mu(x, eta) without t."""

    def __init__(self, obs_dim: int, act_dim: int, hidden, with_time: bool):
        super().__init__()
        self.with_time = with_time
        self.net = mlp(obs_dim + act_dim + int(with_time), hidden, act_dim, act=nn.GELU)

    def forward(self, x, a, t=None):
        parts = [x, a] + ([t] if self.with_time else [])
        return self.net(torch.cat(parts, dim=-1))


@torch.no_grad()
def euler_sample(field: FlowField, x: torch.Tensor, eta: torch.Tensor, steps: int) -> torch.Tensor:
    """Integrate da/dt = v(x, a, t) from t=0 (a = eta) to t=1 with Euler steps; clip to [-1, 1]."""
    a = eta
    for k in range(steps):
        t = torch.full((x.shape[0], 1), k / steps, device=x.device, dtype=x.dtype)
        a = a + field(x, a, t) / steps
    return a.clamp(-1.0, 1.0)


def flow_matching_loss(field: FlowField, x, a, eta, t) -> torch.Tensor:
    """Eq. 15: || v(x, eta_t, t) - (a - eta) ||^2 with eta_t = (1 - t) eta + t a."""
    eta_t = (1.0 - t) * eta + t * a
    return (field(x, eta_t, t) - (a - eta)).square().sum(-1).mean()


def ema_(target: nn.Module, source: nn.Module, rate: float) -> None:
    with torch.no_grad():
        for pt, ps in zip(target.parameters(), source.parameters()):
            pt.lerp_(ps, rate)


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
@dataclass
class OfflineData:
    """Transitions (x, a, r, l(x), x', terminal) as tensors on one device. l(x) belongs to x, not x'."""

    obs: torch.Tensor
    act: torch.Tensor
    rew: torch.Tensor
    ell: torch.Tensor
    next_obs: torch.Tensor
    terminal: torch.Tensor

    @staticmethod
    def from_numpy(device="cpu", **arrays) -> OfflineData:
        t = {k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device) for k, v in arrays.items()}
        return OfflineData(t["obs"], t["act"], t["rew"].reshape(-1), t["ell"].reshape(-1), t["next_obs"],
                           t["terminal"].reshape(-1))

    def __len__(self) -> int:
        return self.obs.shape[0]

    def sample(self, n: int, gen: torch.Generator) -> dict:
        i = torch.randint(0, len(self), (n,), device=self.obs.device, generator=gen)
        return {"obs": self.obs[i], "act": self.act[i], "rew": self.rew[i], "ell": self.ell[i],
                "next_obs": self.next_obs[i], "terminal": self.terminal[i]}


# ----------------------------------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------------------------------
@dataclass
class EpiFlowConfig:
    gamma: float = 0.99
    expectile: float = 0.9  # tau, for V_r, V_s and V_hat
    lam: float = 0.25  # lambda of Eq. 12
    alpha: float = 0.1  # distillation weight of Eq. 17
    flow_steps: int = 10  # Euler steps of the teacher (upstream README); paper Table 7 says 5
    bisection_steps: int = 20
    ema: float = 0.005  # target update rate (upstream README); paper Appendix D says 0.001
    lr: float = 3e-4
    n_q: int = 2
    critic_hidden: tuple = (256, 256)
    actor_hidden: tuple = (512, 512, 512, 512)
    critic_batch: int = 256
    actor_batch: int = 512
    actor_updates: int = 2  # actor and teacher steps per critic step
    z_min: float | None = None  # None: min(r) / (1 - gamma) over the data
    z_max: float | None = None  # None: max(r) / (1 - gamma) over the data
    safety_target: str = "paper"  # or "discounted_hj"
    normalize_q: bool = True
    distill_mean: bool = False  # True: mean over action dims, as upstream (epiflow.py:546); Eq. 16 sums them
    normalize_obs: bool = False
    layer_norm: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["critic_hidden"], d["actor_hidden"] = list(self.critic_hidden), list(self.actor_hidden)
        return d


class EpiFlow(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: EpiFlowConfig, z_range: tuple,
                 obs_mean=None, obs_std=None):
        super().__init__()
        self.cfg, self.obs_dim, self.act_dim = cfg, obs_dim, act_dim
        self.z_min, self.z_max = float(z_range[0]), float(z_range[1])
        ch, ah, ln = cfg.critic_hidden, cfg.actor_hidden, cfg.layer_norm
        self.q_r = Ensemble(obs_dim + act_dim, ch, cfg.n_q, ln)
        self.v_r = Scalar(obs_dim, ch, ln)
        self.q_s = Ensemble(obs_dim + act_dim, ch, cfg.n_q, ln)
        self.v_s = Scalar(obs_dim, ch, ln)
        self.q_hat = Ensemble(obs_dim + 1 + act_dim, ch, cfg.n_q, ln)
        self.v_hat = Scalar(obs_dim + 1, ch, ln)
        self.teacher = FlowField(obs_dim, act_dim, ah, with_time=True)
        self.actor = FlowField(obs_dim, act_dim, ah, with_time=False)
        self.q_r_t, self.q_s_t, self.q_hat_t = (copy.deepcopy(m) for m in (self.q_r, self.q_s, self.q_hat))
        for m in (self.q_r_t, self.q_s_t, self.q_hat_t):
            m.requires_grad_(False)
        mean = torch.zeros(obs_dim) if obs_mean is None else torch.as_tensor(obs_mean, dtype=torch.float32)
        std = torch.ones(obs_dim) if obs_std is None else torch.as_tensor(obs_std, dtype=torch.float32)
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_std", std.clamp_min(1e-6))
        opt = lambda m: torch.optim.Adam(m.parameters(), lr=cfg.lr)
        self.opts = {name: opt(getattr(self, name)) for name in
                     ("q_r", "v_r", "q_s", "v_s", "q_hat", "v_hat", "teacher", "actor")}

    # --- helpers ---
    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.obs_mean) / self.obs_std if self.cfg.normalize_obs else x

    def z_in(self, z: torch.Tensor) -> torch.Tensor:
        """Scale z from [z_min, z_max] to [-1, 1] before a network sees it (input scaling only)."""
        mid, half = 0.5 * (self.z_max + self.z_min), 0.5 * (self.z_max - self.z_min)
        return (z - mid) / half

    def V_hat(self, xn: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.v_hat(xn, self.z_in(z.reshape(-1, 1)))

    def Q_hat(self, xn, z, a, target: bool = False) -> torch.Tensor:
        net = self.q_hat_t if target else self.q_hat
        return net(xn, self.z_in(z.reshape(-1, 1)), a).min(0).values

    def z_star(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        return bisection(lambda xx, z: self.V_hat(xx, z), xn, self.z_min, self.z_max, self.cfg.bisection_steps)

    @torch.no_grad()
    def act(self, x: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        """Deployment: one forward pass of the one-step actor."""
        return self.actor(self.norm(x), eta).clamp(-1.0, 1.0)

    def _step(self, name: str, loss: torch.Tensor) -> None:
        opt = self.opts[name]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # --- Algorithm 1 ---
    def critic_update(self, b: dict, gen: torch.Generator) -> dict:
        cfg, g = self.cfg, self.cfg.gamma
        x, xn2 = self.norm(b["obs"]), self.norm(b["next_obs"])
        a, r, l_x, term = b["act"], b["rew"], b["ell"], b["terminal"]
        live = 1.0 - term
        # z ~ U[z_min, z_max], z' = (z - r)/gamma (Eq. 4)
        z = self.z_min + (self.z_max - self.z_min) * torch.rand(x.shape[0], device=x.device, generator=gen)
        z2 = next_z(z, r, g)
        with torch.no_grad():
            y_hat = epigraph_q_target(l_x, r, z, self.V_hat(xn2, z2), term, g, cfg.safety_target)  # Eq. 8
            y_r = r + g * live * self.v_r(xn2)  # Eq. 30
            vs2 = self.v_s(xn2)
            y_s = torch.where(term > 0.5, l_x, safety_target(l_x, vs2, g, cfg.safety_target))  # Eq. 32
        l_qhat = (self.q_hat(x, self.z_in(z[:, None]), a) - y_hat).square().mean()  # Eq. 9
        self._step("q_hat", l_qhat)
        l_qr = (self.q_r(x, a) - y_r).square().mean()
        self._step("q_r", l_qr)
        with torch.no_grad():
            q_r_min = self.q_r_t(x, a).min(0).values
        l_vr = expectile_loss(q_r_min - self.v_r(x), cfg.expectile)  # Eq. 31
        self._step("v_r", l_vr)
        l_qs = (self.q_s(x, a) - y_s).square().mean()
        self._step("q_s", l_qs)
        with torch.no_grad():
            q_s_min = self.q_s_t(x, a).min(0).values
        l_vs = expectile_loss(q_s_min - self.v_s(x), cfg.expectile)  # Eq. 33
        self._step("v_s", l_vs)
        with torch.no_grad():
            q_hat_min = self.Q_hat(x, z, a, target=True)
            upper = torch.minimum(self.v_r(x) - z, self.v_s(x))  # Eq. 6
        v = self.V_hat(x, z)
        l_dist = expectile_loss(q_hat_min - v, cfg.expectile)  # Eq. 10
        l_reg = torch.relu(v - upper).mean()  # Eq. 11
        self._step("v_hat", l_dist + cfg.lam * l_reg)  # Eq. 12
        for t, s in ((self.q_r_t, self.q_r), (self.q_s_t, self.q_s), (self.q_hat_t, self.q_hat)):
            ema_(t, s, cfg.ema)
        return {"q_hat": l_qhat.detach(), "q_r": l_qr.detach(), "v_r": l_vr.detach(), "q_s": l_qs.detach(),
                "v_s": l_vs.detach(), "v_hat_dist": l_dist.detach(), "v_hat_reg": l_reg.detach(),
                "feasible": (v.detach() >= 0).float().mean()}

    # --- Algorithm 2 ---
    def actor_update(self, b: dict, gen: torch.Generator) -> dict:
        cfg = self.cfg
        x, a = self.norm(b["obs"]), b["act"]
        n = x.shape[0]
        eta = torch.randn(n, self.act_dim, device=x.device, generator=gen)
        t = torch.rand(n, 1, device=x.device, generator=gen)
        l_flow = flow_matching_loss(self.teacher, x, a, eta, t)  # Eq. 15
        self._step("teacher", l_flow)
        eta = torch.randn(n, self.act_dim, device=x.device, generator=gen)
        with torch.no_grad():
            a_teacher = euler_sample(self.teacher, x, eta, cfg.flow_steps)
            zs = bisection(lambda xx, z: self.V_hat(xx, z), x, self.z_min, self.z_max, cfg.bisection_steps)
        a_pi = self.actor(x, eta)
        sq = (a_pi - a_teacher).square()
        distill = sq.mean() if cfg.distill_mean else sq.sum(-1).mean()  # Eq. 16
        q = self.Q_hat(x, zs, a_pi.clamp(-1.0, 1.0))
        q_term = -q.mean()
        if cfg.normalize_q:
            q_term = q_term / (q.detach().abs().mean() + 1e-8)
        self._step("actor", q_term + cfg.alpha * distill)  # Eq. 17
        return {"flow": l_flow.detach(), "distill": distill.detach(), "actor_q": q.detach().mean(),
                "z_star": zs.mean()}

    def update(self, data: OfflineData, gen: torch.Generator) -> dict:
        info = self.critic_update(data.sample(self.cfg.critic_batch, gen), gen)
        for _ in range(self.cfg.actor_updates):
            info.update(self.actor_update(data.sample(self.cfg.actor_batch, gen), gen))
        return info


def z_range_from_rewards(r: np.ndarray, gamma: float) -> tuple:
    """Dataset-supported interval of discounted returns: [min r, max r] / (1 - gamma)."""
    return float(np.min(r)) / (1.0 - gamma), float(np.max(r)) / (1.0 - gamma)


def train(data: OfflineData, cfg: EpiFlowConfig, steps: int, seed: int, log_every: int = 5000,
          obs_stats=None, log=print, resume_path: str | None = None, save_every: int = 10_000) -> EpiFlow:
    """Train for `steps` updates. With resume_path, save the full state (networks, targets, optimizers,
    random generator, step) every save_every steps and continue from it after a restart (preemption)."""
    import os

    torch.manual_seed(seed)
    dev = data.obs.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    r = data.rew.detach().cpu().numpy()
    zr = (cfg.z_min, cfg.z_max) if cfg.z_min is not None else z_range_from_rewards(r, cfg.gamma)
    mean, std = obs_stats if obs_stats is not None else (None, None)
    agent = EpiFlow(data.obs.shape[1], data.act.shape[1], cfg, zr, mean, std).to(dev)
    start = 0
    if resume_path and os.path.exists(resume_path):
        st = torch.load(resume_path, map_location=dev, weights_only=False)
        agent.load_state_dict(st["model"])
        for k, o in agent.opts.items():
            o.load_state_dict(st["opts"][k])
        gen.set_state(st["gen"].to(gen.get_state().device))
        start = st["step"]
        log({"resumed_at_step": start})
    for step in range(start, steps):
        info = agent.update(data, gen)
        if log_every and (step % log_every == 0 or step == steps - 1):
            log({"step": step, **{k: round(float(v), 5) for k, v in info.items()}})
        if resume_path and save_every and (step + 1) % save_every == 0 and step + 1 < steps:
            st = {"model": agent.state_dict(), "opts": {k: o.state_dict() for k, o in agent.opts.items()},
                  "gen": gen.get_state(), "step": step + 1}
            torch.save(st, resume_path + ".part")
            os.replace(resume_path + ".part", resume_path)
    return agent


def checkpoint(agent: EpiFlow) -> dict:
    keep = ("q_r", "v_r", "q_s", "v_s", "q_hat", "v_hat", "teacher", "actor")
    return {"config": agent.cfg.to_dict(), "obs_dim": agent.obs_dim, "act_dim": agent.act_dim,
            "z_range": [agent.z_min, agent.z_max], "obs_mean": agent.obs_mean.cpu(), "obs_std": agent.obs_std.cpu(),
            "state": {k: {n: t.detach().cpu() for n, t in getattr(agent, k).state_dict().items()} for k in keep}}


def load_checkpoint(ck: dict, device="cpu") -> EpiFlow:
    c = dict(ck["config"])
    c["critic_hidden"], c["actor_hidden"] = tuple(c["critic_hidden"]), tuple(c["actor_hidden"])
    agent = EpiFlow(ck["obs_dim"], ck["act_dim"], EpiFlowConfig(**c), tuple(ck["z_range"]),
                    ck["obs_mean"], ck["obs_std"])
    for k, sd in ck["state"].items():
        getattr(agent, k).load_state_dict(sd)
    return agent.to(device).eval()


__all__ = [
    "EpiFlow",
    "EpiFlowConfig",
    "OfflineData",
    "bisection",
    "checkpoint",
    "epigraph_q_target",
    "euler_sample",
    "expectile_loss",
    "flow_matching_loss",
    "load_checkpoint",
    "next_z",
    "safety_target",
    "train",
    "z_range_from_rewards",
]
