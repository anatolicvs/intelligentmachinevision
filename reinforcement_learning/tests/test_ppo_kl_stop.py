"""Tests of algorithms/ppo_kl_stop.py: the worked example of the "develop" path.

Run from reinforcement_learning/:  pixi run --frozen python -m pytest -q tests/test_ppo_kl_stop.py
"""

from __future__ import annotations

import copy

import pytest
import torch

from algorithms.ppo_kl_stop import KL_STOP_FACTOR, PPOKLStopAgent
from exercises.ex3_ppo import PPOAgent
from exercises.ex3_ppo_config import PPO_PARAMETERS as PPO_CFG
from rl import ppo_reference as ref
from rl.buffers import RolloutBuffer

N_STEPS, OBS, ACT = 256, 6, 3
KW = dict(obs_dim=OBS, act_dim=ACT, hidden_sizes=[32, 32], n_steps=N_STEPS, mini_batch_size=64, n_epochs=4,
          learning_rate=1e-3)


def _rollout(agent, seed=0):
    g = torch.Generator().manual_seed(seed)
    buf = RolloutBuffer(obs_dim=OBS, act_dim=ACT, size=N_STEPS, gamma=0.99, gae_lambda=0.95, device=torch.device("cpu"))
    with torch.inference_mode():
        for t in range(N_STEPS):
            obs = torch.randn(1, OBS, generator=g)
            act, _, value, logp, mu, std = agent.select_action(obs)
            buf.store(obs=obs, act=act, rew=float(torch.randn(1, generator=g)), done=(t % 50 == 49), val=value,
                      logp=logp, mu=mu, std=std)
        buf.compute_returns(0.0)
    return buf.get(device=torch.device("cpu"))


def _pair(target_kl):
    torch.manual_seed(0)
    base = PPOAgent(target_kl=target_kl, **KW)
    variant = PPOKLStopAgent(target_kl=target_kl, **KW)
    variant.actor.load_state_dict(copy.deepcopy(base.actor.state_dict()))
    variant.critic.load_state_dict(copy.deepcopy(base.critic.state_dict()))
    return base, variant


def test_without_a_kl_limit_the_variant_is_plain_fixed_step_ppo():
    """target_kl = 1e9: no early stop, and the baseline keeps its step at max_lr = 1e-3. Same parameters result."""
    base, variant = _pair(target_kl=1e9)
    batch = _rollout(base)
    torch.manual_seed(1)
    base.update(batch)
    torch.manual_seed(1)
    variant.update(batch)
    assert variant.num_minibatch_updates == 4 * (N_STEPS // 64) and not variant.stopped_early
    for a, b in zip(base.actor.parameters(), variant.actor.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_a_small_kl_limit_stops_the_updates_early_and_keeps_the_step_size():
    _, variant = _pair(target_kl=1e-6)
    batch = _rollout(variant)
    variant.update(batch)
    assert variant.stopped_early
    assert 1 <= variant.num_minibatch_updates < 4 * (N_STEPS // 64)  # the first minibatch has KL 0: one update at least
    assert variant.learning_rate == 1e-3  # the baseline would have cut it


def test_the_stop_statistic_is_the_sb3_approximate_kl():
    old_logp = torch.randn(64)
    logp = old_logp + 0.1 * torch.randn(64)
    log_ratio = logp - old_logp
    ours = torch.mean((torch.exp(log_ratio) - 1.0) - log_ratio)
    assert torch.allclose(ours, ref.sb3_approx_kl(logp, old_logp))
    assert KL_STOP_FACTOR == 1.5


# --- The clip range and the KL limit are two brakes on one quantity (ours; README "Stage 3") -----------------------


@pytest.mark.parametrize("eps", [0.1, 0.2, 0.3])
def test_kl_of_an_update_at_the_clip_boundary_is_about_half_eps_squared(eps):
    """Half of the samples at log r = +eps, half at -eps: the sample KL is cosh(eps) - 1 = eps^2 / 2 + eps^4 / 24."""
    old_logp = torch.zeros(1000)
    logp = torch.cat([torch.full((500,), eps), torch.full((500,), -eps)])
    kl = ref.sb3_approx_kl(logp, old_logp).item()
    assert kl == pytest.approx(ref.kl_at_clip_boundary(eps), rel=0.01)


def test_the_course_defaults_are_a_matched_pair_and_clip_03_is_not():
    """Course config: clip 0.2, target_kl 0.01, and the step is cut at 2 x target_kl."""
    assert ref.matched_target_kl(0.2, brake_factor=2.0) == pytest.approx(PPO_CFG["target_kl"])
    assert PPO_CFG["clip_ratio"] == 0.2
    # With clip 0.3 and the same target_kl, the brake acts at 0.02. The clip range allows about 0.045.
    assert 2.0 * PPO_CFG["target_kl"] < 0.5 * ref.kl_at_clip_boundary(0.3)
    assert ref.matched_target_kl(0.3, brake_factor=2.0) == pytest.approx(0.0225)
    assert ref.matched_target_kl(0.3, brake_factor=KL_STOP_FACTOR) == pytest.approx(0.03)
    assert ref.matched_target_kl(0.2, brake_factor=KL_STOP_FACTOR) == pytest.approx(0.0133, abs=1e-4)
