"""The advantages of advantages.py in PyTorch, for a trainer that keeps rewards on the GPU (ours).

Same equations, same defaults, same shapes: rewards (B, G, n) -> advantages (B, G). `torch.std` is the sample
standard deviation (unbiased=True), as in the upstream TRL code. Tests: tests/test_advantages.py compares each
function with the NumPy version.
"""

from __future__ import annotations

import torch

EPS = 1e-4


def _check(rewards: torch.Tensor) -> torch.Tensor:
    if rewards.dim() == 2:
        rewards = rewards.unsqueeze(-1)
    if rewards.dim() != 3 or rewards.shape[1] < 2:
        raise ValueError(f"rewards must have the shape (B, G, n) with G >= 2, not {tuple(rewards.shape)}")
    return rewards


def _weights(weights, n: int, like: torch.Tensor) -> torch.Tensor:
    if weights is None:
        return torch.ones(n, dtype=like.dtype, device=like.device)
    w = torch.as_tensor(weights, dtype=like.dtype, device=like.device).reshape(-1)
    if w.numel() != n:
        raise ValueError(f"need {n} weights, got {w.numel()}")
    return w


def _divide(num: torch.Tensor, std: torch.Tensor, eps: float) -> torch.Tensor:
    if eps > 0:
        return num / (std + eps)
    return torch.where(std > 0, num / torch.where(std > 0, std, torch.ones_like(std)), torch.zeros_like(num))


def group_normalize(x: torch.Tensor, eps: float = EPS, scale: bool = True) -> torch.Tensor:
    """Eq. 2 / Eq. 4 along the last axis (the G rollouts of one group)."""
    centered = x - x.mean(dim=-1, keepdim=True)
    if not scale:
        return centered
    return _divide(centered, x.std(dim=-1, keepdim=True), eps)


def grpo_advantages(rewards: torch.Tensor, weights=None, eps: float = EPS, scale: bool = True) -> torch.Tensor:
    """Eq. 1 (weighted, NaN as 0 by nansum) and Eq. 2. scale=False: GRPO w/o std."""
    r = _check(rewards)
    r_sum = (r * _weights(weights, r.shape[-1], r)).nansum(dim=-1)
    return group_normalize(r_sum, eps=eps, scale=scale)


def gdpo_advantages(rewards: torch.Tensor, weights=None, eps: float = EPS, batch_norm: bool = True) -> torch.Tensor:
    """Eq. 4 for each reward (NaN as 0 by nan_to_num), Eq. 5 / Eq. 7, then Eq. 6 over the whole batch."""
    r = torch.nan_to_num(_check(rewards))
    per_reward = group_normalize(r.transpose(1, 2), eps=eps).transpose(1, 2)
    a_sum = (per_reward * _weights(weights, r.shape[-1], r)).sum(dim=-1)
    if not batch_norm:
        return a_sum
    return _divide(a_sum - a_sum.mean(), a_sum.std(), eps)
