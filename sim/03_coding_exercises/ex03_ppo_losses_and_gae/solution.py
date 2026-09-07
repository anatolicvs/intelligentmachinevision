"""Reference solution: PPO core math (GAE, KL, clipped losses, adaptive LR).

This mirrors the on-policy update math used in
``hw4_reinforcement_learning/exercises/ex3_ppo.py`` (PPOAgent) and
``hw4_reinforcement_learning/rl/buffers.py`` (RolloutBuffer.compute_returns),
factored into small, independently testable functions. Dependencies: Python
stdlib, numpy, torch only.
"""

from __future__ import annotations

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: float,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation (GAE-lambda) over one trajectory.

    This is the exact recursion used by ``RolloutBuffer.compute_returns`` in
    hw4 (before the advantage-normalization step, which is a *separate*
    concern and deliberately not part of this function).

    Args:
        rewards: shape (T,), reward r_t received after taking a_t in s_t.
        values: shape (T,), critic estimate V(s_t) for each visited state.
        dones: shape (T,), 1.0 (or True) if the episode terminated *after*
            step t (i.e. s_{t+1} does not exist / is not a real bootstrap
            target), 0.0 (or False) otherwise. Accepts bool or float tensors.
        last_value: scalar V(s_{T}) used to bootstrap the final step -- the
            critic's estimate of the value of the state one step past the
            last stored transition (0.0 if the trajectory truly ended).
        gamma: discount factor.
        lam: GAE lambda, trading bias (lam=0, one-step TD) for variance
            (lam=1, full Monte-Carlo).

    Returns:
        advantages: shape (T,), GAE-lambda advantage estimate A_t.
        returns: shape (T,), rewards-to-go target for the critic,
            returns = advantages + values (the standard GAE identity).

    Recursion (backward through time, t = T-1 .. 0):
        next_val_t   = last_value              if t == T-1 else values[t+1]
        not_terminal = 1 - dones[t]
        delta_t      = rewards[t] + gamma * next_val_t * not_terminal - values[t]
        A_t          = delta_t + gamma * lam * A_{t+1} * not_terminal
    """
    rewards = rewards.float()
    values = values.float()
    dones = dones.float()
    num_steps = rewards.shape[0]

    advantages = torch.zeros_like(rewards)
    advantage = torch.zeros((), dtype=rewards.dtype, device=rewards.device)

    for step in reversed(range(num_steps)):
        if step == num_steps - 1:
            next_val = torch.as_tensor(last_value, dtype=rewards.dtype, device=rewards.device)
        else:
            next_val = values[step + 1]
        not_terminal = 1.0 - dones[step]
        delta = rewards[step] + gamma * next_val * not_terminal - values[step]
        advantage = delta + gamma * lam * advantage * not_terminal
        advantages[step] = advantage

    returns = advantages + values
    return advantages, returns


def gaussian_kl(
    old_mu: torch.Tensor,
    old_std: torch.Tensor,
    mu: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Mean KL divergence KL(old || new) between diagonal Gaussians.

    For a single action dimension with old N(old_mu, old_std^2) and new
    N(mu, std^2):

        KL = log(std / old_std) + (old_std^2 + (old_mu - mu)^2) / (2 * std^2) - 0.5

    Args:
        old_mu, old_std, mu, std: shape (B, act_dim).

    Returns:
        scalar tensor: sum over action dimensions, mean over the batch.
    """
    kl_per_dim = (
        torch.log(std / old_std)
        + (old_std.pow(2) + (old_mu - mu).pow(2)) / (2.0 * std.pow(2))
        - 0.5
    )
    kl_per_sample = kl_per_dim.sum(dim=-1)
    return kl_per_sample.mean()


def clipped_surrogate_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    clip_ratio: float,
) -> torch.Tensor:
    """PPO clipped surrogate objective, as a loss to be *minimized*.

    ratio_t         = exp(logp_t - old_logp_t)                  (pi_new / pi_old)
    clipped_ratio_t = clamp(ratio_t, 1 - clip_ratio, 1 + clip_ratio)
    objective_t     = min(ratio_t * A_t, clipped_ratio_t * A_t)
    loss            = -mean_t(objective_t)

    The `min` (not the clip alone) is what makes this a pessimistic lower
    bound on the unclipped importance-sampled objective, and what keeps a
    gradient signal when the ratio has moved the *wrong* way (see the
    "ratio outside clip range" test and the README follow-up on why PPO
    uses min-and-clip rather than clip alone).
    """
    ratio = torch.exp(logp - old_logp)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
    objective = torch.min(ratio * advantages, clipped_ratio * advantages)
    return -objective.mean()


def clipped_value_loss(
    values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    clip_ratio: float,
) -> torch.Tensor:
    """PPO clipped value loss (same trust-region idea applied to the critic).

    value_loss_unclipped = (values - returns)^2
    value_clipped         = old_values + clamp(values - old_values, -clip_ratio, clip_ratio)
    value_loss_clipped    = (value_clipped - returns)^2
    loss                   = mean(max(value_loss_unclipped, value_loss_clipped))

    Taking the max (not just the clipped loss) means clipping never makes
    the reported loss *smaller* than the true unclipped error -- it only
    prevents a single update from moving the value function too far from
    where it was before this update, exactly like the actor clip prevents
    the policy from moving too far from pi_old.
    """
    value_loss_unclipped = (values - returns).pow(2)
    value_clipped = old_values + torch.clamp(values - old_values, -clip_ratio, clip_ratio)
    value_loss_clipped = (value_clipped - returns).pow(2)
    value_loss = torch.max(value_loss_unclipped, value_loss_clipped)
    return value_loss.mean()


def entropy_loss(entropy: torch.Tensor) -> torch.Tensor:
    """Entropy regularization term, as a loss to be *minimized*.

    PPO adds an entropy *bonus* to the objective it maximizes (to keep
    exploring and avoid premature collapse of the Gaussian policy std).
    As a loss to minimize this is the negative mean entropy; the caller is
    responsible for scaling by ``entropy_coeff`` before adding it into the
    total loss (mirrors hw4, where the coefficient lives on the PPOAgent
    and is applied when the total loss is assembled).
    """
    return -entropy.mean()


def adaptive_learning_rate(
    kl: float,
    current_lr: float,
    target_kl: float,
    min_lr: float = 1e-5,
    max_lr: float = 1e-3,
) -> float:
    """Adaptive step-size rule driven by the observed KL divergence.

    This is a cheap substitute for TRPO's exact trust-region constraint:
    instead of solving a constrained optimization problem every update, PPO
    (in the hw4 implementation) monitors how far the policy actually moved
    after a gradient step and shrinks or grows the learning rate for the
    *next* step accordingly.

        kl > 2 * target_kl        -> shrink: lr / 1.5   (moved too far, back off)
        0 < kl < target_kl / 1.5  -> grow:   lr * 1.5    (moved too little, speed up)
        otherwise                 -> unchanged

    The result is always clamped to [min_lr, max_lr].
    """
    new_lr = current_lr
    if kl > target_kl * 2.0:
        new_lr = current_lr / 1.5
    elif 0.0 < kl < target_kl / 1.5:
        new_lr = current_lr * 1.5
    return float(min(max(new_lr, min_lr), max_lr))
