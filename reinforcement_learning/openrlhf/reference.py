"""The RLHF losses and advantages of the lesson in plain PyTorch (ours), written from the papers.

Each function names its source. tests/test_reference.py and the Kaggle notebook check each one against the
OpenRLHF function of the pinned commit 83b31ec (upstream.py loads them). Shapes: B sequences, T answer tokens,
`mask` is 1 on answer tokens and 0 on padding.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# Reward model ---------------------------------------------------------------------------------------------------
def bradley_terry_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor, margin: torch.Tensor | None = None):
    """-log sigma(r_c - r_r - m), mean over pairs. Bradley-Terry preference model (Ouyang et al. 2022, eq. 1)."""
    d = r_chosen - r_rejected - (0 if margin is None else margin)
    return -F.logsigmoid(d).mean()


def pairwise_accuracy(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> float:
    return (r_chosen > r_rejected).float().mean().item()


# DPO family -----------------------------------------------------------------------------------------------------
def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta: float, label_smoothing: float = 0.0, ipo: bool = False):
    """Sequence log-probs in, (loss, implicit chosen reward, implicit rejected reward) out.

    DPO: -log sigma(beta * h), h = (log pi_c - log pi_r) - (log ref_c - log ref_r)  (Rafailov et al. 2023, eq. 7).
    cDPO: labels flipped with probability eps: (1-eps) * DPO(h) + eps * DPO(-h)  (Mitchell 2023, eq. 3).
    IPO: (h - 1/(2 beta))^2  (Azar et al. 2023, eq. 17).
    """
    h = (pi_c - pi_r) - (ref_c - ref_r)
    if ipo:
        losses = (h - 1.0 / (2.0 * beta)) ** 2
    else:
        losses = -(1 - label_smoothing) * F.logsigmoid(beta * h) - label_smoothing * F.logsigmoid(-beta * h)
    return losses.mean(), beta * (pi_c - ref_c).detach(), beta * (pi_r - ref_r).detach()


# KL estimators (Schulman 2020, http://joschu.net/blog/kl-approx.html), per token, log r = log pi - log pi_ref -----
def kl_k1(logp, logp_ref):
    return (logp - logp_ref).clamp(-10, 10)


def kl_k2(logp, logp_ref):
    return ((logp - logp_ref) ** 2 / 2).clamp(-10, 10)


def kl_k3(logp, logp_ref):
    lr = (logp - logp_ref).clamp(min=-10)
    return (torch.exp(-lr) - 1 + lr).clamp(-10, 10)


# Rewards and advantages -----------------------------------------------------------------------------------------
def last_token_index(mask: torch.Tensor) -> torch.Tensor:
    """Index of the last 1 in each row of the mask."""
    t = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    return torch.where(mask.bool(), t, torch.full_like(t, -1)).max(dim=1).values


def token_rewards(r: torch.Tensor, kl: torch.Tensor, kl_coef: float, mask: torch.Tensor) -> torch.Tensor:
    """KL in the reward: r_t = -beta * KL_t, and the sequence reward r is added at the last answer token
    (Ouyang et al. 2022, eq. 2; REINFORCE++ paper, eq. for r(s_t, a_t))."""
    out = -kl_coef * kl
    out = out.clone()
    out[torch.arange(len(r)), last_token_index(mask)] += r.to(out.dtype)
    return out


def discounted_returns(rewards: torch.Tensor, mask: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """G_t = sum_{k>=t} gamma^(k-t) r_k over answer tokens; padding tokens carry the next return unchanged."""
    out = torch.zeros_like(rewards)
    g = torch.zeros(rewards.shape[0], dtype=rewards.dtype)
    for t in reversed(range(rewards.shape[1])):
        m = mask[:, t].bool()
        g = torch.where(m, rewards[:, t] * m + gamma * g, g)
        out[:, t] = g
    return out


def whiten(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """(x - mean) / std over all answer tokens of the whole batch (population std)."""
    m = mask.float()
    mean = (x * m).sum() / m.sum()
    var = ((x - mean) ** 2 * m).sum() / m.sum()
    return (x - mean) * var.clamp(min=eps).rsqrt()


def group_baseline(r: torch.Tensor, n: int, kind: str) -> torch.Tensor:
    """Sequence rewards of B = P * n samples (n answers per prompt, prompt-major order) after the group baseline.

    reinforce_baseline, dr_grpo: r - mean of the group (REINFORCE++-baseline, Dr. GRPO)
    rloo: r - mean of the other n-1 answers (Ahmadian et al. 2024)
    group_norm: (r - mean) / (std + 1e-9) of the group (GRPO, Shao et al. 2024); a group with equal rewards gets 0
    reinforce: no baseline
    """
    g = r.reshape(-1, n)
    if kind == "rloo":
        g = g - (g.sum(-1, keepdim=True) - g) / (n - 1)
    elif kind in ("reinforce_baseline", "dr_grpo"):
        g = g - g.mean(-1, keepdim=True)
    elif kind == "group_norm":
        same = (g.max(-1, keepdim=True).values == g.min(-1, keepdim=True).values)
        g = (g - g.mean(-1, keepdim=True)) / (g.std(-1, keepdim=True) + 1e-9)
        g = torch.where(same, torch.zeros_like(g), g)
    elif kind != "reinforce":
        raise ValueError(kind)
    return g.reshape(-1)


def reinforce_pp_advantages(r, logp, logp_ref, mask, kl_coef: float, n: int = 1, kind: str = "reinforce",
                            gamma: float = 1.0, std_norm: bool = True):
    """REINFORCE++ (Hu 2025, arXiv 2501.03262): group baseline (optional), KL in the token reward, return-to-go,
    then normalization of the advantages over the whole global batch (not per prompt).
    Only `reinforce` and `reinforce_baseline` get the global whitening; RLOO and GRPO keep their own scale."""
    shaped = group_baseline(r, n, kind)
    rewards = token_rewards(shaped, kl_k1(logp, logp_ref), kl_coef, mask)
    adv = discounted_returns(rewards, mask, gamma)
    if kind in ("reinforce", "reinforce_baseline"):
        if std_norm:
            adv = whiten(adv, mask)
        else:
            adv = adv - (adv * mask).sum() / mask.sum()
    return adv


def gae(values: torch.Tensor, rewards: torch.Tensor, mask: torch.Tensor, gamma: float, lambd: float):
    """Generalized advantage estimation (Schulman et al. 2016): delta_t = r_t + gamma V_{t+1} - V_t,
    A_t = sum_k (gamma lambda)^k delta_{t+k}; returns = A + V. The value after the last answer token is 0."""
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(B, dtype=rewards.dtype)
    next_v = torch.zeros(B, dtype=rewards.dtype)
    for t in reversed(range(T)):
        m = mask[:, t].bool()
        delta = rewards[:, t] + gamma * next_v - values[:, t]
        a = delta + gamma * lambd * last
        last = torch.where(m, a, last)
        next_v = torch.where(m, values[:, t], next_v)
        adv[:, t] = torch.where(m, a, torch.zeros_like(a))
    return adv, (adv + values) * mask


# PPO clipped policy loss -----------------------------------------------------------------------------------------
def ppo_clip_loss(logp, logp_old, adv, mask, eps_low: float = 0.2, eps_high: float = 0.2):
    """-min(rho A, clip(rho, 1-eps_low, 1+eps_high) A), mean over answer tokens (Schulman et al. 2017, eq. 7)."""
    rho = (logp - logp_old).clamp(-20, 20).exp()
    loss = -torch.min(rho * adv, rho.clamp(1 - eps_low, 1 + eps_high) * adv)
    return (loss * mask).sum() / mask.sum()
