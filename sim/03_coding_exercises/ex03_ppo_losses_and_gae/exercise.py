"""Candidate-facing exercise: PPO core math (GAE, KL, clipped losses, adaptive LR).

INTERVIEW FRAMING
------------------
What the interviewer says (verbatim-style prompt):

    "You've told me you've implemented PPO before. Let's do the core math
    live. I'll give you the signatures; don't worry about the training
    loop, environment, or networks -- just the pieces that make PPO
    *PPO* rather than plain policy gradient: the advantage estimator, the
    trust-region-by-clipping surrogate loss, the clipped value loss, and
    the KL-driven learning-rate rule some implementations use in place of
    a hard KL constraint. I'll ask you to reason about a couple of edge
    cases as you go -- what happens when lambda is 0 or 1, what happens to
    the gradient when the ratio has already left the clip range."

Time budget: 15-25 minutes for the code, 5-10 more for follow-ups.

What a strong solution shows:
    - Gets the GAE backward recursion right, including the `not_terminal`
      masking (bootstrapping must stop at episode boundaries) and the
      distinction between `last_value` (bootstrap past the final stored
      step) and `values[t+1]` (bootstrap inside the trajectory).
    - States clearly, without being asked, that lambda=0 collapses GAE to
      the one-step TD residual and lambda=1 to Monte-Carlo return minus
      baseline -- and can say which one is high-bias/low-variance and
      which is low-bias/high-variance.
    - Implements the surrogate loss with `min(ratio*A, clip(ratio)*A)`, not
      just the clip term alone, and can explain in one sentence why the
      `min` matters (it keeps a gradient signal when the ratio has already
      moved to the "wrong" side, see Hint 3 / README follow-ups).
    - Gets the sign conventions right throughout (PPO *maximizes* an
      objective; every loss returned here is written so a plain gradient
      *descent* step on it does the right thing).
    - Does not silently forget the `not_terminal` gate on the *recursive*
      GAE term as well as the *bootstrap* term (a very common bug: masking
      the delta but not the lambda-weighted carry-over).

Dependencies: Python stdlib, numpy, torch only.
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

    # Hint 1: Walk backward through time (reversed range), carrying a single
    #   running scalar `advantage` forward from step T-1 down to step 0 --
    #   you cannot vectorize this cleanly because A_t depends on A_{t+1}.
    # Hint 2: There are TWO separate bootstrap values to get right: the
    #   value used inside `delta_t` (next state's value, or `last_value` at
    #   the final step) and the `not_terminal` mask, which must zero out
    #   BOTH the `next_val` bootstrap term in delta AND the recursive
    #   `gamma * lam * A_{t+1}` carry-over -- a done flag should sever the
    #   advantage chain, not just the value bootstrap.
    # Hint 3: `returns` is not a separate computation: once you have
    #   advantages, `returns = advantages + values` follows directly from
    #   how GAE is derived (it's a telescoped sum of TD residuals added to
    #   V(s_t)).
    """
    raise NotImplementedError("TODO")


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

    # Hint 1: This is the closed-form KL between two univariate Gaussians,
    #   applied per action dimension. For a diagonal (independent-dims)
    #   Gaussian, the joint KL is just the sum of the per-dimension KLs.
    # Hint 2: Compute a per-(sample, dim) KL tensor first, `sum` over the
    #   last (action) dimension, THEN `mean` over the batch dimension --
    #   summing over dims and averaging over the batch are not
    #   interchangeable operations, get the order right.
    # Hint 3: Sanity-check by setting old==new: every term should vanish
    #   (log(1) - 0, plus (std^2 + 0)/(2*std^2) - 0.5 = 0.5 - 0.5 = 0).
    """
    raise NotImplementedError("TODO")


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

    # Hint 1: The ratio must be computed from a log-prob *difference* inside
    #   an `exp`, not from raw probabilities -- you only ever have log
    #   probabilities available from the policy.
    # Hint 2: PPO's paper objective is *maximized*; a loss function you feed
    #   to an optimizer that does gradient *descent* needs the negative of
    #   that objective, averaged over the batch.
    # Hint 3: Compute both `ratio * advantages` and `clipped_ratio *
    #   advantages` and take the elementwise `min` of the two BEFORE
    #   averaging and negating -- do not clip first and discard the
    #   unclipped branch.
    """
    raise NotImplementedError("TODO")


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

    # Hint 1: `old_values` (V_old(s), a constant from the rollout, detached)
    #   plays the same role here that `old_logp` plays in the surrogate
    #   loss -- it anchors how far this update is allowed to move the
    #   prediction, not the value's absolute accuracy.
    # Hint 2: Build the clipped prediction as
    #   `old_values + clamp(values - old_values, -clip_ratio, clip_ratio)`,
    #   NOT `clamp(values, ...)` directly -- the clip is on the *change*
    #   from the old prediction, mirroring the clip on the *ratio* (a
    #   relative change), not on the raw output.
    # Hint 3: Take the elementwise `max` of the unclipped and clipped
    #   squared errors before the final `mean` -- this is a *pessimistic*
    #   (upper-bound) choice, the opposite direction from the `min` used in
    #   the surrogate loss, and it's worth being able to say why in the
    #   interview (see README follow-ups).
    """
    raise NotImplementedError("TODO")


def entropy_loss(entropy: torch.Tensor) -> torch.Tensor:
    """Entropy regularization term, as a loss to be *minimized*.

    PPO adds an entropy *bonus* to the objective it maximizes (to keep
    exploring and avoid premature collapse of the Gaussian policy std).
    As a loss to minimize this is the negative mean entropy; the caller is
    responsible for scaling by ``entropy_coeff`` before adding it into the
    total loss (mirrors hw4, where the coefficient lives on the PPOAgent
    and is applied when the total loss is assembled).

    # Hint 1: One line. Maximizing entropy as part of a larger objective you
    #   maximize is the same as minimizing negative entropy as part of a
    #   loss you minimize.
    """
    raise NotImplementedError("TODO")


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

    # Hint 1: This is a plain if/elif on the scalar `kl` value -- no
    #   tensors, no gradients involved, this runs *between* optimizer
    #   steps, not inside the loss computation.
    # Hint 2: The "grow" branch should only fire when `kl` is strictly
    #   positive and below `target_kl / 1.5` -- a KL of exactly 0 (e.g. the
    #   very first iteration, or numerical degeneracy) should NOT trigger a
    #   learning-rate increase.
    # Hint 3: Clamp the final result into [min_lr, max_lr] with min/max (or
    #   `torch.clamp`-style logic) regardless of which branch fired --
    #   including the "unchanged" branch, in case `current_lr` was already
    #   out of bounds.
    """
    raise NotImplementedError("TODO")
