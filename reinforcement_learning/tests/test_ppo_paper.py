"""The course PPO (exercises/ex3_ppo.py, rl/buffers.py) against the PPO paper and Stable-Baselines3.

Run from reinforcement_learning/:  pixi run --frozen python -m pytest -q tests/test_ppo_paper.py
Paper: research/ppo_1707.06347.pdf. Reference functions: rl/ppo_reference.py. Digest: third_party/_digests/ppo.md.
"""

from __future__ import annotations

import pytest
import torch

from exercises.ex3_ppo import PPOAgent
from rl import ppo_reference as ref
from rl.buffers import RolloutBuffer

torch.manual_seed(0)
N = 256


def _batch(scale=0.5):
    old_logp = torch.randn(N)
    logp = old_logp + scale * torch.randn(N)  # ratios spread on both sides of [0.8, 1.2]
    adv = torch.randn(N)
    return logp, old_logp, adv


def _agent(**kw):
    return PPOAgent(obs_dim=4, act_dim=2, hidden_sizes=[16], **kw)


# --- Eq. (7): the clipped surrogate ------------------------------------------------------------------------------


def test_course_surrogate_is_minus_l_clip():
    logp, old_logp, adv = _batch()
    agent = _agent(clip_ratio=0.2)
    assert torch.allclose(agent.compute_surrogate_loss(logp, old_logp, adv), -ref.l_clip(logp, old_logp, adv, 0.2))


@pytest.mark.parametrize("adv_sign, r, grad_zero", [
    (+1.0, 1.5, True),   # A > 0 and r > 1 + eps: clipped, no incentive to move further (Figure 1, left)
    (+1.0, 0.5, False),  # A > 0 and r < 1 - eps: min picks r A, gradient flows
    (-1.0, 0.5, True),   # A < 0 and r < 1 - eps: clipped (Figure 1, right)
    (-1.0, 1.5, False),  # A < 0 and r > 1 + eps: the change makes the objective worse, so it counts
])
def test_figure1_where_the_gradient_vanishes(adv_sign, r, grad_zero):
    logp = torch.tensor([float(torch.log(torch.tensor(r)))], requires_grad=True)
    loss = -ref.l_clip(logp, torch.zeros(1), torch.tensor([adv_sign]), eps=0.2)
    loss.backward()
    assert (abs(logp.grad.item()) < 1e-12) == grad_zero


def test_l_clip_is_a_lower_bound_of_l_cpi():
    """Section 3: the minimum makes L^CLIP a pessimistic bound on L^CPI, equal to first order at r = 1."""
    logp, old_logp, adv = _batch()
    r = ref.ratio(logp, old_logp)
    per_t_clip = torch.min(r * adv, torch.clamp(r, 0.8, 1.2) * adv)
    assert torch.all(per_t_clip <= r * adv + 1e-7)
    assert torch.isclose(ref.l_clip(old_logp, old_logp, adv), ref.l_cpi(old_logp, old_logp, adv))


# --- Section 4: adaptive KL coefficient; analytic Gaussian KL ------------------------------------------------------


def test_adaptive_beta_rule():
    assert ref.adaptive_beta(0.001, 0.01, 1.0) == 0.5  # d < d_targ / 1.5
    assert ref.adaptive_beta(0.02, 0.01, 1.0) == 2.0  # d > d_targ * 1.5
    assert ref.adaptive_beta(0.01, 0.01, 1.0) == 1.0


def test_course_kl_equals_torch_gaussian_kl():
    mu0, mu1 = torch.randn(N, 3), torch.randn(N, 3)
    s0, s1 = torch.rand(N, 3) + 0.2, torch.rand(N, 3) + 0.2
    expect = torch.distributions.kl_divergence(torch.distributions.Normal(mu0, s0),
                                               torch.distributions.Normal(mu1, s1)).sum(-1).mean()
    assert torch.allclose(_agent().compute_kl_mean(mu0, s0, mu1, s1), expect, atol=1e-5)


def test_course_learning_rate_follows_kl_like_table4():
    """Not the beta rule: the course adapts the Adam step size to the KL (paper Table 4 and footnote 3)."""
    agent = _agent(target_kl=0.01)
    assert agent.adjust_learning_rate(0.05, 3e-4) == pytest.approx(2e-4)  # KL > 2 x target: lr / 1.5
    assert agent.adjust_learning_rate(0.001, 3e-4) == pytest.approx(4.5e-4)  # KL < target / 1.5: lr x 1.5
    assert agent.adjust_learning_rate(0.01, 3e-4) == pytest.approx(3e-4)


# --- Eqs. (10)-(12): advantage estimators --------------------------------------------------------------------------


def _buffer_returns(rewards, values, last_value, gamma, lam):
    T = len(rewards)
    buf = RolloutBuffer(obs_dim=1, act_dim=1, size=T, gamma=gamma, gae_lambda=lam, device=torch.device("cpu"))
    for t in range(T):
        buf.store(torch.zeros(1), torch.zeros(1), float(rewards[t]), False, float(values[t]), 0.0, torch.zeros(1),
                  torch.ones(1))
    buf.compute_returns(last_value)
    return buf.ret_buf - buf.val_buf  # = the raw GAE advantages (adv_buf is normalized afterwards)


def test_course_gae_equals_eq11_and_eq12():
    rewards, values = torch.randn(20), torch.randn(20)
    got = _buffer_returns(rewards, values, 0.7, 0.99, 0.95)
    assert torch.allclose(got, ref.gae(rewards, values, 0.7, 0.99, 0.95), atol=1e-4)


def test_gae_with_lambda_one_is_eq10():
    rewards, values = torch.randn(15), torch.randn(15)
    assert torch.allclose(ref.gae(rewards, values, 0.3, 0.99, 1.0), ref.nstep_advantage(rewards, values, 0.3, 0.99),
                          atol=1e-4)


# --- Eq. (9) and Stable-Baselines3 ----------------------------------------------------------------------------------


def test_sb3_without_extras_is_minus_eq9():
    """With per-batch normalization off, no value clipping and c1 = vf_coef, SB3 minimizes -L^{CLIP+VF+S}."""
    logp, old_logp, adv = _batch()
    v, v_old, ret, ent = torch.randn(N), torch.randn(N), torch.randn(N), torch.rand(N)
    sb3 = ref.sb3_ppo_loss(logp, old_logp, adv, v, v_old, ret, ent, ent_coef=0.01, vf_coef=0.5,
                           normalize_advantage=False)
    paper = ref.l_clip_vf_s(logp, old_logp, adv, v, ret, ent, eps=0.2, c1=0.5, c2=0.01)
    assert torch.allclose(sb3, -paper, atol=1e-6)


def test_course_applies_the_configured_loss_coefficients():
    """The course scales each loss inside its own function: c_s at ex3_ppo.py:176, c_v (c1 of Eq. 9) at :198."""
    logp, old_logp, adv = _batch()
    v, v_old, ret = torch.randn(N), torch.randn(N), torch.randn(N)
    one = _agent(value_loss_coeff=1.0, surrogate_loss_coeff=1.0)
    scaled = _agent(value_loss_coeff=0.01, surrogate_loss_coeff=0.5)
    assert torch.allclose(scaled.compute_value_loss(v, v_old, ret), 0.01 * one.compute_value_loss(v, v_old, ret))
    assert torch.allclose(scaled.compute_surrogate_loss(logp, old_logp, adv),
                          0.5 * one.compute_surrogate_loss(logp, old_logp, adv))


def test_sb3_approx_kl_is_close_to_true_kl_for_small_steps():
    old_logp = torch.randn(N)
    logp = old_logp + 0.01 * torch.randn(N)
    assert ref.sb3_approx_kl(logp, old_logp) >= 0
    assert ref.sb3_approx_kl(logp, old_logp) < 1e-3
