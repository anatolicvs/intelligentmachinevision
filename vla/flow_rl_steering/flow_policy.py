# SPDX-License-Identifier: Apache-2.0
"""The base policy: a flow-matching model of action chunks, trained by behavior cloning, then frozen.

Training (flow matching, the convention of fundamentals/flow_matching/: t = 0 noise, t = 1 data):
    x_t = (1 - t) w + t a,     loss = || v_theta(x_t, t, s) - (a - w) ||^2,     w ~ N(0, I), t ~ pi0 time density
The batch uses `interpolate`, `conditional_velocity` and `sample_pi0_time` of the flow-matching lesson.

Sampling is deterministic for a given start noise w (Euler, N steps):
    x_0 = w,   x_{k+1} = x_k + (1/N) v_theta(x_k, k/N, s),   Phi(s, w) = x_N
So the base policy is the map Phi(s, .) applied to w ~ N(0, I). Noise steering (DSRL) chooses w instead.

Inversion (as in Flow Reversal Steering and FlowDAgger, which integrate the flow backward): for a target chunk a,
the Euler steps run backward with a fixed-point solve of each implicit step, then Adam refines w on
|| Phi(s, w) - a ||^2, optionally inside the box [-b, b]^D.
"""
from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
import torch
from torch import nn

from fundamentals.flow_matching.paths import conditional_velocity, interpolate, sample_pi0_time
from fundamentals.flow_matching.train import FREQUENCIES

from .env import ACT_DIM, OBS_DIM


@dataclasses.dataclass(frozen=True)
class FlowConfig:
    horizon: int = 8          # control steps in one chunk
    hidden: int = 512
    layers: int = 3
    euler_steps: int = 10

    @property
    def dim(self) -> int:
        return self.horizon * ACT_DIM


class VelocityNet(nn.Module):
    """v_theta(x, t, s): an MLP on (s, x, t, sin and cos of 2 pi f t for f in FREQUENCIES)."""

    def __init__(self, cfg: FlowConfig):
        super().__init__()
        self.cfg = cfg
        n_in = OBS_DIM + cfg.dim + 1 + 2 * len(FREQUENCIES)
        layers, width = [], n_in
        for _ in range(cfg.layers):
            layers += [nn.Linear(width, cfg.hidden), nn.SiLU()]
            width = cfg.hidden
        layers.append(nn.Linear(width, cfg.dim))
        self.mlp = nn.Sequential(*layers)
        self.register_buffer("freq", torch.tensor(FREQUENCIES, dtype=torch.float32))

    def forward(self, x: torch.Tensor, t, obs: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(-1, 1).expand(len(x), 1)
        phase = 2.0 * math.pi * t * self.freq
        return self.mlp(torch.cat((obs, x, t, torch.sin(phase), torch.cos(phase)), dim=1))


class FlowPolicy(nn.Module):
    """The frozen base: Phi(s, w), its inverse and the stochastic base policy Phi(s, w ~ N(0, I))."""

    def __init__(self, cfg: FlowConfig = FlowConfig()):
        super().__init__()
        self.cfg = cfg
        self.net = VelocityNet(cfg)

    def phi(self, obs: torch.Tensor, w: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        """Deterministic Euler sampler from t = 0 (noise w) to t = 1 (chunk). Shapes (B, 6), (B, D) -> (B, D)."""
        n = steps or self.cfg.euler_steps
        x = w
        for k in range(n):
            x = x + self.net(x, k / n, obs) / n
        return x

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """The base policy: w ~ N(0, I), then Phi."""
        w = torch.randn(len(obs), self.cfg.dim, generator=generator, device=obs.device)
        return self.phi(obs, w)

    @torch.no_grad()
    def invert(self, obs: torch.Tensor, a: torch.Tensor, fixed_point: int = 20) -> torch.Tensor:
        """Backward Euler steps: solve x_k = x_{k+1} - v(x_k, t_k) / N for each k by fixed-point iteration."""
        n = self.cfg.euler_steps
        x = a
        for k in reversed(range(n)):
            y = x - self.net(x, (k + 1) / n, obs) / n
            for _ in range(fixed_point):
                y = x - self.net(y, k / n, obs) / n
            x = y
        return x

    def refine(self, obs: torch.Tensor, a: torch.Tensor, w0: torch.Tensor, bound: float | None = None,
               iters: int = 300, lr: float = 0.05, clip: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Adam on || Phi(s, w) - a ||^2 from w0 (step size falls to 0 on a cosine); with `bound` the iterate
        stays in [-bound, bound]^D. Each row keeps the best iterate it reached, so the result is never worse
        than w0 (after its projection into the box).

        clip=True compares the command that the scene executes, clip(Phi(s, w), -1, 1), with a.
        Returns (w, rms): for each row the root mean square over the components of the difference to a.
        """
        def residual(w, for_grad):
            x = self.phi(obs, w)
            if clip:   # a component beyond the limit on the side of a target at the limit is exact
                x = x.clamp(-1.0, 1.0) if not for_grad else torch.where(
                    ((a >= 1) & (x >= 1)) | ((a <= -1) & (x <= -1)), a, x)
            return x - a

        for p in self.parameters():
            p.requires_grad_(False)
        w = w0.clone() if bound is None else w0.clamp(-bound, bound)
        best_w = w.clone()
        with torch.no_grad():
            best = (residual(w, False) ** 2).mean(dim=1).sqrt()
        w.requires_grad_(True)
        opt = torch.optim.Adam([w], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        for _ in range(iters):
            opt.zero_grad()
            err = (residual(w, True) ** 2).sum(dim=1)
            err.sum().backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                if bound is not None:
                    w.clamp_(-bound, bound)
                rms = (residual(w, False) ** 2).mean(dim=1).sqrt()
                better = rms < best
                best = torch.where(better, rms, best)
                best_w[better] = w[better]
        return best_w, best


def flow_batch(obs: np.ndarray, act: np.ndarray, batch: int, rng: np.random.Generator):
    """One batch of the flow-matching loss: (s, x_t, t, target) with target = a - w (fundamentals/flow_matching)."""
    i = rng.integers(0, len(obs), size=batch)
    x1 = act[i]
    x0 = rng.standard_normal(x1.shape)
    t = sample_pi0_time(batch, rng)
    xt = interpolate(x0, x1, t[:, None])
    target = conditional_velocity(x0, x1, t[:, None])
    return obs[i], xt, t, target


def train_base(obs: np.ndarray, act: np.ndarray, cfg: FlowConfig, steps: int, batch: int, lr: float,
               seed: int, device: str, log_every: int = 500, writer=None) -> tuple[FlowPolicy, list]:
    """Behavior cloning with the flow-matching loss, Adam with a cosine step size. Returns the policy and the loss log.
    `writer` (a TensorBoard SummaryWriter) receives the loss, step size, gradient norm, samples/s and GPU memory."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = FlowPolicy(cfg).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    log, block, start = [], [], time.time()
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    for step in range(1, steps + 1):
        s, xt, t, target = (as_t(v) for v in flow_batch(obs, act, batch, rng))
        loss = ((policy.net(xt, t, s) - target) ** 2).sum(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        if writer is not None and step % log_every == 0:
            grad_norm = float(nn.utils.clip_grad_norm_(policy.parameters(), float("inf")))   # norm only
        opt.step()
        sched.step()
        block.append(loss.item())
        if step % log_every == 0:
            seconds = time.time() - start
            log.append({"step": step, "loss": float(np.mean(block)), "seconds": round(seconds, 1)})
            if writer is not None:
                writer.add_scalar("loss/flow_matching", log[-1]["loss"], step)
                writer.add_scalar("train/learning_rate", sched.get_last_lr()[0], step)
                writer.add_scalar("train/grad_norm", grad_norm, step)
                writer.add_scalar("perf/samples_per_second", step * batch / seconds, step)
                if torch.cuda.is_available():
                    writer.add_scalar("perf/gpu_memory_max_allocated_gib", torch.cuda.max_memory_allocated() / 2**30,
                                      step)
            block = []
    policy.eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    return policy, log


def save(policy: FlowPolicy, path) -> None:
    torch.save({"config": dataclasses.asdict(policy.cfg), "state": policy.state_dict()}, path)


def load(path, device: str = "cpu") -> FlowPolicy:
    blob = torch.load(path, map_location=device, weights_only=True)
    policy = FlowPolicy(FlowConfig(**blob["config"])).to(device)
    policy.load_state_dict(blob["state"])
    policy.eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    return policy
