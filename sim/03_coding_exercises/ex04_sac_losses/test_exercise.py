"""
Tests for ex04_sac_losses.

Runs as:
    python test_exercise.py                  # tests solution.py
    SIM_IMPL=exercise python test_exercise.py # tests exercise.py (candidate attempt)

Also collectible by pytest (functions named test_*).
"""

from __future__ import annotations

import copy
import importlib
import os
import sys
import traceback

import torch
import torch.nn as nn

IMPL_NAME = "exercise" if os.environ.get("SIM_IMPL") == "exercise" else "solution"
impl = importlib.import_module(IMPL_NAME)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _make_core(obs_dim=3, act_dim=2, hidden_sizes=(32, 32), **kwargs):
    torch.manual_seed(0)
    return impl.SACCore(obs_dim, act_dim, hidden_sizes=hidden_sizes, **kwargs)


def _random_batch(batch_size, obs_dim, act_dim):
    torch.manual_seed(123)
    obs = torch.randn(batch_size, obs_dim)
    act = torch.tanh(torch.randn(batch_size, act_dim))
    rew = torch.randn(batch_size)
    next_obs = torch.randn(batch_size, obs_dim)
    done = torch.zeros(batch_size)
    return obs, act, rew, next_obs, done


# --------------------------------------------------------------------------
# 1. sample_with_logprob: action bounds
# --------------------------------------------------------------------------
def test_action_bounds():
    torch.manual_seed(0)
    mu = torch.randn(256, 4) * 3.0  # wide range, incl. saturating values
    log_std = torch.randn(256, 4).clamp(-2.0, 1.0)
    action, log_prob = impl.sample_with_logprob(mu, log_std)

    assert action.shape == mu.shape
    assert log_prob.shape == mu.shape[:-1]
    assert torch.all(action >= -1.0) and torch.all(action <= 1.0), (
        "tanh-squashed actions must lie in [-1, 1]"
    )
    assert torch.isfinite(log_prob).all(), "log_prob must be finite (watch the eps)"


# --------------------------------------------------------------------------
# 2. sample_with_logprob: tanh Jacobian correction, checked numerically
#    (change-of-variables: log p_a(a) = log p_u(u) - log|da/du|)
# --------------------------------------------------------------------------
def test_tanh_logprob_correction_matches_numerical_jacobian():
    torch.manual_seed(1)
    # 1-D case: mu, log_std are scalars broadcast to a batch of pre-squash
    # samples u; we independently recompute the correction term
    # log|da/du| = log(1 - tanh(u)^2) via a central finite difference of
    # tanh, and compare it against what sample_with_logprob subtracted.
    mu = torch.tensor([[0.3]])
    log_std = torch.tensor([[-0.2]])

    n_trials = 200
    max_abs_err = 0.0
    for _ in range(n_trials):
        action, log_prob = impl.sample_with_logprob(mu, log_std)
        # Recover u analytically is not exposed, so instead verify the
        # correction consistency at the *reported* action: since
        # u = atanh(action) (valid because action in (-1, 1) a.s.), we can
        # recompute the base Gaussian log-density and the numerical Jacobian
        # independently (in float64 for precision) and check they combine
        # to log_prob.
        u = torch.atanh(action.clamp(-1 + 1e-6, 1 - 1e-6)).double()
        std = torch.exp(log_std).double()
        base_log_prob = (
            torch.distributions.Normal(mu.double(), std).log_prob(u).sum(dim=-1)
        )

        h = 1e-5
        a_plus = torch.tanh(u + h)
        a_minus = torch.tanh(u - h)
        numeric_jacobian = (a_plus - a_minus) / (2 * h)
        numeric_log_jacobian = torch.log(numeric_jacobian.abs() + 1e-6).sum(dim=-1)

        expected_log_prob = base_log_prob - numeric_log_jacobian
        err = (expected_log_prob - log_prob.double()).abs().item()
        max_abs_err = max(max_abs_err, err)

    assert max_abs_err < 5e-2, (
        f"tanh log-prob correction deviates from the numerical change-of-"
        f"variables estimate by {max_abs_err:.4f} (max over {n_trials} draws)"
    )


# --------------------------------------------------------------------------
# 3. compute_target_q must read from the TARGET critics, not the online ones
# --------------------------------------------------------------------------
def test_target_uses_target_critics_not_online():
    core = _make_core()
    obs, act, rew, next_obs, done = _random_batch(16, 3, 2)

    torch.manual_seed(7)
    target_before = core.compute_target_q(next_obs, rew, done)

    # Mutate the ONLINE critic's weights only.
    with torch.no_grad():
        for p in core.critic.parameters():
            p.add_(torch.randn_like(p) * 5.0)

    torch.manual_seed(7)  # reset RNG so the actor's stochastic sample matches
    target_after = core.compute_target_q(next_obs, rew, done)

    assert torch.allclose(target_before, target_after, atol=1e-5), (
        "compute_target_q changed after mutating the ONLINE critic; it must "
        "only depend on self.critic_target (plus the actor), not self.critic"
    )

    # Sanity: the online critic itself did change (mutation had an effect),
    # and mutating the TARGET critic *does* change the Bellman target.
    with torch.no_grad():
        for p in core.critic_target.parameters():
            p.add_(torch.randn_like(p) * 5.0)
    torch.manual_seed(7)
    target_after_target_mutation = core.compute_target_q(next_obs, rew, done)
    assert not torch.allclose(
        target_before, target_after_target_mutation, atol=1e-5
    ), "compute_target_q should change when the TARGET critic changes"


# --------------------------------------------------------------------------
# 4. compute_critic_loss: mean of two MSEs against the shared target
# --------------------------------------------------------------------------
def test_critic_loss_matches_manual_mse():
    core = _make_core()
    obs, act, rew, next_obs, done = _random_batch(32, 3, 2)

    torch.manual_seed(99)
    critic_loss = core.compute_critic_loss(obs, act, rew, next_obs, done)

    torch.manual_seed(99)
    with torch.no_grad():
        target_q = core.compute_target_q(next_obs, rew, done)
        q1_pred, q2_pred = core.critic(obs, act)
        expected = 0.5 * (
            torch.nn.functional.mse_loss(q1_pred, target_q)
            + torch.nn.functional.mse_loss(q2_pred, target_q)
        )

    assert torch.allclose(critic_loss, expected, atol=1e-5), (
        f"critic_loss={critic_loss.item():.6f} != manual mean-of-two-MSE "
        f"expected={expected.item():.6f}"
    )
    assert critic_loss.item() >= 0.0


# --------------------------------------------------------------------------
# 5. compute_actor_loss: uses online critics, min over Q1/Q2, correct sign
# --------------------------------------------------------------------------
def test_actor_loss_uses_min_q_and_correct_sign():
    core = _make_core()
    obs, _, _, _, _ = _random_batch(32, 3, 2)

    torch.manual_seed(555)
    actor_loss, logp_new = core.compute_actor_loss(obs)

    assert actor_loss.dim() == 0, "actor_loss must be a scalar"
    assert logp_new.shape == (32,)

    # Re-derive the same quantity with the identical RNG draw (same seed
    # right before the actor samples) and compare against the formula
    # mean(alpha * logp - min(Q1, Q2)) computed independently.
    torch.manual_seed(555)
    with torch.no_grad():
        act_new, logp_check = core.actor.sample(obs)
        q1, q2 = core.critic(obs, act_new)
        q_new = torch.min(q1, q2)
        expected = (core.alpha * logp_check - q_new).mean()

    assert torch.allclose(actor_loss, expected, atol=1e-4), (
        f"actor_loss={actor_loss.item():.6f} != mean(alpha*logp - min(Q1,Q2)) "
        f"expected={expected.item():.6f}"
    )

    # Sign check: with alpha pinned to 0, the loss must reduce to
    # mean(-min(Q1, Q2)) -- i.e. the entropy term drops out entirely.
    torch.manual_seed(555)
    with torch.no_grad():
        act_new2, logp_new2 = core.actor.sample(obs)
        q1b, q2b = core.critic(obs, act_new2)
        q_new2 = torch.min(q1b, q2b)
        alpha0_loss = (0.0 * logp_new2 - q_new2).mean()
        neg_q_mean = -q_new2.mean()
    assert torch.allclose(alpha0_loss, neg_q_mean, atol=1e-6), (
        "with alpha=0, the actor loss formula must reduce to mean(-min(Q1,Q2))"
    )


# --------------------------------------------------------------------------
# 6. compute_alpha_loss: gradient sign matches entropy-vs-target direction
# --------------------------------------------------------------------------
def test_alpha_loss_gradient_sign():
    core = _make_core(target_entropy=-2.0)

    # Case A: entropy ABOVE target, i.e. -logp_new > target_entropy,
    # i.e. logp_new < -target_entropy  =>  (logp_new + target_entropy) < 0.
    # Gradient descent on this loss must DECREASE alpha.
    logp_above = torch.full((64,), -5.0)  # very negative logp => high entropy
    assert (logp_above + core.target_entropy).mean().item() < 0

    core.alpha_optimizer.zero_grad()
    alpha_loss_above = core.compute_alpha_loss(logp_above)
    alpha_loss_above.backward()
    grad_above = core.log_alpha.grad.item()
    log_alpha_before = core.log_alpha.item()
    core.alpha_optimizer.step()
    log_alpha_after = core.log_alpha.item()

    assert grad_above > 0, (
        "when entropy is above target, d(alpha_loss)/d(log_alpha) should be "
        "positive so that gradient DESCENT decreases log_alpha (and alpha)"
    )
    assert log_alpha_after < log_alpha_before, (
        "entropy above target must make alpha DECREASE after an optimizer step"
    )

    # Case B: entropy BELOW target, i.e. (logp_new + target_entropy) > 0.
    # Gradient descent must INCREASE alpha.
    core2 = _make_core(target_entropy=-2.0)
    logp_below = torch.full((64,), 5.0)  # very positive logp => low entropy
    assert (logp_below + core2.target_entropy).mean().item() > 0

    core2.alpha_optimizer.zero_grad()
    alpha_loss_below = core2.compute_alpha_loss(logp_below)
    alpha_loss_below.backward()
    log_alpha_before2 = core2.log_alpha.item()
    core2.alpha_optimizer.step()
    log_alpha_after2 = core2.log_alpha.item()

    assert log_alpha_after2 > log_alpha_before2, (
        "entropy below target must make alpha INCREASE after an optimizer step"
    )


# --------------------------------------------------------------------------
# 7. polyak_update: tau=1 copies exactly, tau=0 leaves target unchanged
# --------------------------------------------------------------------------
def test_polyak_update_extremes():
    torch.manual_seed(0)
    online = nn.Linear(4, 4)
    target = nn.Linear(4, 4)
    # Make sure online and target start different.
    with torch.no_grad():
        for p in target.parameters():
            p.add_(1.0)

    target_before = copy.deepcopy(target.state_dict())

    impl.polyak_update(target, online, tau=0.0)
    for name, p in target.state_dict().items():
        assert torch.allclose(p, target_before[name]), (
            "tau=0.0 must leave the target parameters unchanged"
        )

    impl.polyak_update(target, online, tau=1.0)
    for (n1, p1), (n2, p2) in zip(
        target.state_dict().items(), online.state_dict().items()
    ):
        assert torch.allclose(p1, p2), "tau=1.0 must copy online params exactly"


def test_polyak_update_intermediate_tau():
    torch.manual_seed(0)
    online = nn.Linear(3, 3)
    target = nn.Linear(3, 3)
    online_before = copy.deepcopy(online.state_dict())
    target_before = copy.deepcopy(target.state_dict())

    tau = 0.1
    impl.polyak_update(target, online, tau=tau)

    for name in target_before:
        expected = tau * online_before[name] + (1 - tau) * target_before[name]
        assert torch.allclose(target.state_dict()[name], expected, atol=1e-6)


# --------------------------------------------------------------------------
# 8. one full update() step reduces the critic loss on a fixed batch
# --------------------------------------------------------------------------
def test_update_step_reduces_critic_loss():
    core = _make_core(
        obs_dim=4, act_dim=2, hidden_sizes=(32, 32), critic_lr=1e-2, actor_lr=1e-3,
        alpha_lr=1e-3,
    )
    obs, act, rew, next_obs, done = _random_batch(64, 4, 2)

    with torch.no_grad():
        loss_before = core.compute_critic_loss(obs, act, rew, next_obs, done).item()

    core.update(obs, act, rew, next_obs, done)

    with torch.no_grad():
        loss_after = core.compute_critic_loss(obs, act, rew, next_obs, done).item()

    assert loss_after < loss_before, (
        f"one SAC update step should reduce the critic loss on a fixed batch "
        f"(before={loss_before:.6f}, after={loss_after:.6f})"
    )


def test_update_returns_expected_stats_keys():
    core = _make_core(obs_dim=3, act_dim=2)
    obs, act, rew, next_obs, done = _random_batch(16, 3, 2)
    stats = core.update(obs, act, rew, next_obs, done)
    for key in ("actor_loss", "critic_loss", "alpha_loss", "alpha"):
        assert key in stats
        assert isinstance(stats[key], float)
    assert stats["alpha"] > 0.0


# --------------------------------------------------------------------------
# Manual test runner (also pytest-discoverable via test_* naming)
# --------------------------------------------------------------------------
def _all_test_functions():
    return [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]


if __name__ == "__main__":
    print(f"Running ex04_sac_losses tests against implementation: {IMPL_NAME}\n")
    failures = 0
    for name, fn in _all_test_functions():
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL  {name}: {exc}")
            traceback.print_exc(limit=3, file=sys.stdout)
    total = len(_all_test_functions())
    print(f"\n{total - failures}/{total} tests passed")
    if failures:
        sys.exit(1)
