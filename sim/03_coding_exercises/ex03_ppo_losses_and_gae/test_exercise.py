"""Tests for ex03_ppo_losses_and_gae.

Runs both as a plain script (``python test_exercise.py``) and under pytest.

By default this imports the reference implementation from ``solution.py``.
Set the environment variable SIM_IMPL=exercise to instead test your own
attempt in ``exercise.py``:

    SIM_IMPL=exercise python test_exercise.py
"""

from __future__ import annotations

import importlib
import math
import os
import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

_IMPL_NAME = "exercise" if os.environ.get("SIM_IMPL") == "exercise" else "solution"
impl = importlib.import_module(_IMPL_NAME)

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# compute_gae
# ---------------------------------------------------------------------------


def test_gae_lambda_zero_equals_td_residual():
    """With lambda=0, GAE collapses to the one-step TD residual delta_t."""
    rewards = torch.tensor([1.0, 0.0, 2.0])
    values = torch.tensor([0.5, 1.0, 0.0])
    dones = torch.tensor([0.0, 0.0, 0.0])
    last_value = 3.0
    gamma = 0.9
    lam = 0.0

    advantages, returns = impl.compute_gae(rewards, values, dones, last_value, gamma, lam)

    # Hand-computed deltas:
    # delta_2 = r_2 + gamma * last_value - v_2 = 2.0 + 0.9*3.0 - 0.0 = 4.7
    # delta_1 = r_1 + gamma * v_2 - v_1        = 0.0 + 0.9*0.0 - 1.0 = -1.0
    # delta_0 = r_0 + gamma * v_1 - v_0        = 1.0 + 0.9*1.0 - 0.5 = 1.4
    expected_adv = torch.tensor([1.4, -1.0, 4.7])
    assert torch.allclose(advantages, expected_adv, atol=1e-5), advantages
    expected_ret = expected_adv + values
    assert torch.allclose(returns, expected_ret, atol=1e-5), returns


def test_gae_lambda_one_equals_mc_minus_value():
    """With lambda=1 (and no terminations), GAE equals the discounted
    Monte-Carlo return minus V(s_t)."""
    rewards = torch.tensor([1.0, 0.0, 2.0])
    values = torch.tensor([0.5, 1.0, 0.0])
    dones = torch.tensor([0.0, 0.0, 0.0])
    last_value = 3.0
    gamma = 0.9
    lam = 1.0

    advantages, returns = impl.compute_gae(rewards, values, dones, last_value, gamma, lam)

    # Discounted MC return-to-go from each step, bootstrapped with last_value
    # at the true end of the rollout (since done=0 everywhere, the
    # trajectory is treated as continuing past the buffer via last_value).
    g2 = rewards[2] + gamma * last_value
    g1 = rewards[1] + gamma * g2
    g0 = rewards[0] + gamma * g1
    expected_ret = torch.tensor([g0, g1, g2])
    expected_adv = expected_ret - values

    assert torch.allclose(advantages, expected_adv, atol=1e-4), advantages
    assert torch.allclose(returns, expected_ret, atol=1e-4), returns


def test_gae_done_severs_advantage_chain():
    """A done flag must zero out both the value bootstrap AND the
    lambda-weighted recursive carry-over, not just one of the two."""
    rewards = torch.tensor([1.0, 5.0, 2.0])
    values = torch.tensor([0.0, 0.0, 0.0])
    dones = torch.tensor([0.0, 1.0, 0.0])  # episode ends after step 1
    last_value = 100.0  # would dominate the result if not masked correctly
    gamma = 0.99
    lam = 0.95

    advantages, returns = impl.compute_gae(rewards, values, dones, last_value, gamma, lam)

    # Step 2 (after the done): delta_2 = r_2 + gamma*last_value - v_2, uses
    # last_value as normal (it's the final step of the buffer).
    delta_2 = rewards[2] + gamma * last_value - values[2]
    assert math.isclose(advantages[2].item(), delta_2.item(), rel_tol=1e-4)

    # Step 1 is terminal: delta_1 = r_1 + gamma*v_2*0 - v_1 = r_1 (bootstrap
    # masked), and the recursive term from step 2 must ALSO be masked away
    # by not_terminal at step 1, so advantage_1 == delta_1 == r_1 exactly,
    # independent of advantages[2] / last_value.
    assert math.isclose(advantages[1].item(), rewards[1].item(), rel_tol=1e-6)

    # Step 0: delta_0 = r_0 + gamma*v_1*1 - v_0 = r_0; advantage_0 =
    # delta_0 + gamma*lam*advantage_1*1 (step 0 is not terminal, so the
    # step-1 advantage DOES propagate back to step 0).
    delta_0 = rewards[0]
    expected_adv_0 = delta_0 + gamma * lam * advantages[1]
    assert math.isclose(advantages[0].item(), expected_adv_0.item(), rel_tol=1e-4)


def test_gae_returns_equals_advantages_plus_values():
    rewards = torch.tensor([0.3, -0.2, 1.1, 0.0])
    values = torch.tensor([0.1, 0.2, -0.1, 0.4])
    dones = torch.tensor([0.0, 0.0, 0.0, 1.0])
    advantages, returns = impl.compute_gae(rewards, values, dones, 0.0, 0.95, 0.9)
    assert torch.allclose(returns, advantages + values, atol=1e-6)


# ---------------------------------------------------------------------------
# gaussian_kl
# ---------------------------------------------------------------------------


def test_kl_zero_for_identical_distributions():
    mu = torch.tensor([[0.1, -0.3, 1.2]])
    std = torch.tensor([[0.5, 0.8, 1.0]])
    kl = impl.gaussian_kl(mu, std, mu, std)
    assert torch.allclose(kl, torch.tensor(0.0), atol=1e-6), kl


def test_kl_matches_closed_form_1d():
    old_mu = torch.tensor([[0.0]])
    old_std = torch.tensor([[1.0]])
    mu = torch.tensor([[1.0]])
    std = torch.tensor([[2.0]])
    kl = impl.gaussian_kl(old_mu, old_std, mu, std)

    # KL(N(0,1) || N(1,2^2)) = log(2/1) + (1^2 + (0-1)^2)/(2*2^2) - 0.5
    #                        = log(2) + 2/8 - 0.5 = log(2) - 0.25
    expected = math.log(2.0) + (1.0 + 1.0) / (2.0 * 4.0) - 0.5
    assert math.isclose(kl.item(), expected, rel_tol=1e-5)


def test_kl_sums_over_action_dims_means_over_batch():
    old_mu = torch.zeros(4, 2)
    old_std = torch.ones(4, 2)
    mu = torch.zeros(4, 2)
    std = torch.full((4, 2), 2.0)
    kl = impl.gaussian_kl(old_mu, old_std, mu, std)
    # Per-dim KL(N(0,1)||N(0,4)) = log(2) + 1/8 - 0.5, identical for both
    # dims and all batch elements -> sum over 2 dims, mean over batch is
    # just 2x the per-dim value.
    per_dim = math.log(2.0) + 1.0 / 8.0 - 0.5
    assert math.isclose(kl.item(), 2.0 * per_dim, rel_tol=1e-5)


# ---------------------------------------------------------------------------
# clipped_surrogate_loss
# ---------------------------------------------------------------------------


def test_surrogate_loss_gradient_sign_positive_advantage():
    """With positive advantage and ratio inside the clip range, increasing
    logp (relative to old_logp) should decrease the loss (i.e. gradient
    w.r.t. logp is negative)."""
    logp = torch.tensor([0.0], requires_grad=True)
    old_logp = torch.tensor([0.0])
    adv = torch.tensor([1.0])
    loss = impl.clipped_surrogate_loss(logp, old_logp, adv, clip_ratio=0.2)
    loss.backward()
    assert logp.grad.item() < 0.0, logp.grad


def test_surrogate_loss_gradient_sign_negative_advantage():
    """With negative advantage, increasing logp should increase the loss
    (gradient w.r.t. logp is positive) -- the optimizer should push the
    probability of a bad action down."""
    logp = torch.tensor([0.0], requires_grad=True)
    old_logp = torch.tensor([0.0])
    adv = torch.tensor([-1.0])
    loss = impl.clipped_surrogate_loss(logp, old_logp, adv, clip_ratio=0.2)
    loss.backward()
    assert logp.grad.item() > 0.0, logp.grad


def test_surrogate_loss_zero_gradient_when_ratio_clipped_and_moving_further_out():
    """If advantage > 0 and the ratio is already above 1+clip_ratio, further
    increasing logp (pushing the ratio further above the clip) must not
    change the loss -- the min() picks the clipped (flat) branch."""
    clip_ratio = 0.2
    # old_logp - logp chosen so ratio = exp(logp - old_logp) is well above 1.2
    old_logp = torch.tensor([0.0])
    logp = torch.tensor([1.0], requires_grad=True)  # ratio = e^1 ≈ 2.72
    adv = torch.tensor([1.0])
    loss = impl.clipped_surrogate_loss(logp, old_logp, adv, clip_ratio=clip_ratio)
    loss.backward()
    assert logp.grad.item() == 0.0, logp.grad


def test_surrogate_loss_nonzero_gradient_when_ratio_clipped_but_wrong_direction():
    """If advantage > 0 (this was a GOOD action) but the ratio has already
    fallen below 1-clip_ratio (the new policy made that good action much
    LESS likely -- a bad update), the min() must keep the *unclipped*
    branch active so the gradient stays nonzero and keeps pushing the
    ratio back up. This is exactly the case the PPO paper uses to justify
    min(...) instead of clipping alone: clipping alone would zero the
    gradient here and never correct the bad update."""
    clip_ratio = 0.2
    old_logp = torch.tensor([0.0])
    logp = torch.tensor([-1.0], requires_grad=True)  # ratio = e^-1 ≈ 0.37 < 0.8
    adv = torch.tensor([1.0])
    loss = impl.clipped_surrogate_loss(logp, old_logp, adv, clip_ratio=clip_ratio)
    loss.backward()
    assert logp.grad.item() != 0.0, logp.grad
    # And the direction should push logp UP (increase the ratio back toward 1).
    assert logp.grad.item() < 0.0, logp.grad


def test_surrogate_loss_scalar_output():
    logp = torch.tensor([0.1, -0.2, 0.05])
    old_logp = torch.tensor([0.0, 0.0, 0.0])
    adv = torch.tensor([1.0, -1.0, 0.5])
    loss = impl.clipped_surrogate_loss(logp, old_logp, adv, clip_ratio=0.2)
    assert loss.dim() == 0


# ---------------------------------------------------------------------------
# clipped_value_loss
# ---------------------------------------------------------------------------


def test_value_loss_equals_unclipped_when_change_small():
    """When |values - old_values| is well inside clip_ratio, clipping is a
    no-op and clipped_value_loss must equal the plain MSE loss."""
    old_values = torch.tensor([1.0, 2.0, -0.5])
    values = old_values + torch.tensor([0.01, -0.02, 0.005])  # tiny changes
    returns = torch.tensor([1.5, 1.5, 0.0])
    clip_ratio = 0.2

    loss = impl.clipped_value_loss(values, old_values, returns, clip_ratio)
    expected = (values - returns).pow(2).mean()
    assert torch.allclose(loss, expected, atol=1e-6)


def test_value_loss_equals_max_of_clipped_and_unclipped():
    """General definition check: for a move that is large relative to
    clip_ratio, clipped_value_loss must equal max(unclipped_mse,
    clipped_mse) exactly (elementwise, then averaged) -- not just one of
    the two branches picked ahead of time."""
    old_values = torch.tensor([0.0, 1.0, -2.0])
    returns = torch.tensor([0.0, 0.0, 0.0])
    clip_ratio = 0.2
    values = torch.tensor([10.0, 1.15, -1.5])  # large, then small, then large changes

    loss = impl.clipped_value_loss(values, old_values, returns, clip_ratio)
    value_clipped = old_values + torch.clamp(values - old_values, -clip_ratio, clip_ratio)
    expected_clipped = (value_clipped - returns).pow(2)
    expected_unclipped = (values - returns).pow(2)
    expected = torch.max(expected_unclipped, expected_clipped).mean()
    assert torch.allclose(loss, expected, atol=1e-6)


def test_value_loss_clipping_caps_the_credit_for_overshooting_toward_target():
    """Construct a case where moving `values` far past `old_values` lands
    it exactly on `returns` (zero unclipped error) but the move exceeds
    clip_ratio: the clipped branch must then dominate via max(), so the
    reported loss is strictly positive even though the raw prediction is
    perfect -- clipping prevents a single update from getting "full credit"
    for an overly large step."""
    old_values = torch.tensor([0.0])
    returns = torch.tensor([5.0])
    clip_ratio = 0.2
    values = torch.tensor([5.0])  # unclipped error is exactly zero

    loss = impl.clipped_value_loss(values, old_values, returns, clip_ratio)
    assert loss.item() > 0.0


# ---------------------------------------------------------------------------
# entropy_loss
# ---------------------------------------------------------------------------


def test_entropy_loss_is_negative_mean():
    entropy = torch.tensor([1.0, 2.0, 3.0])
    loss = impl.entropy_loss(entropy)
    assert math.isclose(loss.item(), -2.0, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# adaptive_learning_rate
# ---------------------------------------------------------------------------


def test_adaptive_lr_shrinks_when_kl_too_high():
    lr = impl.adaptive_learning_rate(kl=0.1, current_lr=3e-4, target_kl=0.01)
    assert math.isclose(lr, 3e-4 / 1.5, rel_tol=1e-6)


def test_adaptive_lr_grows_when_kl_too_low():
    lr = impl.adaptive_learning_rate(kl=0.001, current_lr=3e-4, target_kl=0.01)
    assert math.isclose(lr, 3e-4 * 1.5, rel_tol=1e-6)


def test_adaptive_lr_unchanged_in_dead_zone():
    lr = impl.adaptive_learning_rate(kl=0.008, current_lr=3e-4, target_kl=0.01)
    assert math.isclose(lr, 3e-4, rel_tol=1e-6)


def test_adaptive_lr_zero_kl_does_not_grow():
    """kl == 0 must not trigger the growth branch (guards against a
    degenerate/first-iteration KL of exactly zero blowing up the LR)."""
    lr = impl.adaptive_learning_rate(kl=0.0, current_lr=3e-4, target_kl=0.01)
    assert math.isclose(lr, 3e-4, rel_tol=1e-6)


def test_adaptive_lr_respects_min_bound():
    lr = impl.adaptive_learning_rate(
        kl=10.0, current_lr=1.2e-5, target_kl=0.01, min_lr=1e-5, max_lr=1e-3
    )
    assert lr == 1e-5


def test_adaptive_lr_respects_max_bound():
    lr = impl.adaptive_learning_rate(
        kl=1e-6, current_lr=9e-4, target_kl=0.01, min_lr=1e-5, max_lr=1e-3
    )
    assert lr == 1e-3


# ---------------------------------------------------------------------------
# __main__ runner: discover and run every test_* function, print PASS/FAIL,
# exit non-zero on any failure. Works standalone AND is fully compatible
# with pytest collection (plain test_* functions with asserts).
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_functions = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]

    print(f"Running {len(test_functions)} tests against implementation: {_IMPL_NAME!r}\n")

    num_passed = 0
    num_failed = 0
    for name, fn in test_functions:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - want to report any failure
            num_failed += 1
            print(f"FAIL {name}: {exc.__class__.__name__}: {exc}")
            if not isinstance(exc, (AssertionError, NotImplementedError)):
                traceback.print_exc()
        else:
            num_passed += 1
            print(f"PASS {name}")

    print(f"\n{num_passed} passed, {num_failed} failed out of {len(test_functions)} tests")
    sys.exit(0 if num_failed == 0 else 1)
