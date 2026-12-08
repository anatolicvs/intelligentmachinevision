"""PPO equations exactly as written in the paper, plus the Stable-Baselines3 loss, as small reference functions.

Paper: Schulman, Wolski, Dhariwal, Radford, Klimov. "Proximal Policy Optimization Algorithms". arXiv 1707.06347v2
(research/ppo_1707.06347.pdf). Equation numbers below are the paper's.
SB3: stable_baselines3 2.9.0, stable_baselines3/ppo/ppo.py (lines cited at each function).

These functions are for teaching and testing: tests/test_ppo_paper.py checks the course implementation
(exercises/ex3_ppo.py, rl/buffers.py) against them. Digest: third_party/_digests/ppo.md.
"""

from __future__ import annotations

import torch


def ratio(logp: torch.Tensor, old_logp: torch.Tensor) -> torch.Tensor:
    """r_t(theta) = pi_theta(a_t|s_t) / pi_theta_old(a_t|s_t), computed from log-probabilities (Section 3)."""
    return torch.exp(logp - old_logp)


def l_cpi(logp, old_logp, adv) -> torch.Tensor:
    """Eq. (6): L^CPI = E_t[r_t A_t]. The unclipped surrogate ("No clipping or penalty" in Table 1)."""
    return torch.mean(ratio(logp, old_logp) * adv)


def l_clip(logp, old_logp, adv, eps: float = 0.2) -> torch.Tensor:
    """Eq. (7): L^CLIP = E_t[min(r_t A_t, clip(r_t, 1 - eps, 1 + eps) A_t)]. To be MAXIMIZED."""
    r = ratio(logp, old_logp)
    return torch.mean(torch.min(r * adv, torch.clamp(r, 1.0 - eps, 1.0 + eps) * adv))


def l_klpen(logp, old_logp, adv, kl, beta: float) -> torch.Tensor:
    """Eq. (8): L^KLPEN = E_t[r_t A_t - beta KL[pi_old(.|s_t), pi(.|s_t)]]. `kl` holds KL per sample."""
    return torch.mean(ratio(logp, old_logp) * adv - beta * kl)


def adaptive_beta(d: float, d_targ: float, beta: float) -> float:
    """Section 4: if d < d_targ / 1.5 then beta / 2; if d > d_targ * 1.5 then beta * 2; else unchanged."""
    if d < d_targ / 1.5:
        return beta / 2.0
    if d > d_targ * 1.5:
        return beta * 2.0
    return beta


def l_clip_vf_s(logp, old_logp, adv, value, value_target, entropy, eps=0.2, c1=1.0, c2=0.0) -> torch.Tensor:
    """Eq. (9): L^{CLIP+VF+S} = E_t[L^CLIP_t - c1 (V(s_t) - V_t^targ)^2 + c2 S[pi](s_t)]. To be MAXIMIZED."""
    return l_clip(logp, old_logp, adv, eps) - c1 * torch.mean((value - value_target) ** 2) + c2 * torch.mean(entropy)


def nstep_advantage(rewards, values, last_value, gamma: float) -> torch.Tensor:
    """Eq. (10): A_t = -V(s_t) + r_t + gamma r_{t+1} + ... + gamma^{T-t-1} r_{T-1} + gamma^{T-t} V(s_T).

    The paper prints the exponent of the last reward as T-t+1; the sum runs to r_{T-1}, so the exponent is T-t-1.
    """
    T = len(rewards)
    out = torch.zeros(T)
    for t in range(T):
        g = sum(gamma ** (k - t) * rewards[k] for k in range(t, T))
        out[t] = -values[t] + g + gamma ** (T - t) * last_value
    return out


def gae(rewards, values, last_value, gamma: float, lam: float) -> torch.Tensor:
    """Eqs. (11)-(12): A_t = sum_{k>=t} (gamma lam)^(k-t) delta_k, delta_t = r_t + gamma V(s_{t+1}) - V(s_t).

    One segment without episode ends, written as the explicit sum of the paper (not the backward recursion).
    """
    T = len(rewards)
    v_next = torch.cat([torch.as_tensor(values[1:], dtype=torch.float32), torch.tensor([float(last_value)])])
    delta = torch.as_tensor(rewards, dtype=torch.float32) + gamma * v_next - torch.as_tensor(values, dtype=torch.float32)
    return torch.stack([sum((gamma * lam) ** (k - t) * delta[k] for k in range(t, T)) for t in range(T)])


def sb3_ppo_loss(logp, old_logp, adv, values, old_values, returns, entropy, clip_range=0.2, clip_range_vf=None,
                 ent_coef=0.0, vf_coef=0.5, normalize_advantage=True) -> torch.Tensor:
    """Stable-Baselines3 2.9.0 PPO minibatch loss (ppo.py:219-256). To be MINIMIZED.

    Differences to the paper: advantage normalization per minibatch (:219), optional value clipping (:236-243),
    value loss = MSE without a 1/2 (:244), loss = policy + ent_coef * (-entropy) + vf_coef * value (:256).
    """
    if normalize_advantage and len(adv) > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    r = ratio(logp, old_logp)
    policy_loss = -torch.min(adv * r, adv * torch.clamp(r, 1 - clip_range, 1 + clip_range)).mean()
    values_pred = values if clip_range_vf is None else old_values + torch.clamp(values - old_values, -clip_range_vf,
                                                                                clip_range_vf)
    value_loss = torch.mean((returns - values_pred) ** 2)
    entropy_loss = -torch.mean(entropy)
    return policy_loss + ent_coef * entropy_loss + vf_coef * value_loss


def sb3_approx_kl(logp, old_logp) -> torch.Tensor:
    """SB3 early-stop statistic (ppo.py:263-264): mean((r - 1) - log r). Training stops if > 1.5 * target_kl."""
    log_ratio = logp - old_logp
    return torch.mean((torch.exp(log_ratio) - 1) - log_ratio)


# --- Ours, not from the paper: how the clip range and a KL limit fit together ----------------------------------------


def kl_at_clip_boundary(eps: float) -> float:
    """KL(old || new) of an update that moves each sample to the edge of the clip range: about eps^2 / 2.

    Derivation (ours). Near r = 1, KL(old || new) = E_old[(r - 1) - log r] ~ E_old[(log r)^2] / 2.
    The clip of Eq. (7) stops the gradient of a sample when its ratio leaves [1 - eps, 1 + eps] on the side that
    the advantage favors. So one rollout can move the policy until |log r| is near eps for many samples.
    Then KL ~ eps^2 / 2: 0.005 for eps = 0.1, 0.02 for eps = 0.2, 0.045 for eps = 0.3.
    This is a scale, not a bound: samples with the other advantage sign can move farther.
    """
    return 0.5 * eps * eps


def matched_target_kl(eps: float, brake_factor: float) -> float:
    """The target_kl at which a KL brake acts at the KL scale of the clip range, not far below it.

    A KL brake acts when KL > brake_factor * target_kl. The course rule `adjust_learning_rate` cuts the step at
    brake_factor = 2.0 (exercises/ex3_ppo.py:142). KL early stopping acts at 1.5 (stable_baselines3/ppo/ppo.py:267).
    With eps = 0.2 and the course rule this gives 0.01: the default of exercises/ex3_ppo_config.py.
    """
    return kl_at_clip_boundary(eps) / brake_factor
