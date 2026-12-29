# SPDX-License-Identifier: Apache-2.0
"""The flow policy, the two action spaces, GAE, the PPO loss and SAC, each against an independent computation."""
from __future__ import annotations

import math
import pickle

import numpy as np
import pytest
import torch

from fundamentals.flow_matching import fields
from vla.flow_rl_steering import flow_policy as fp
from vla.flow_rl_steering import ppo, sac
from vla.flow_rl_steering.steering import SteeredBatch
from vla.rl_post_training.algorithms import ppo_loss

CFG = fp.FlowConfig(horizon=4, hidden=64, layers=2, euler_steps=10)


@pytest.fixture(scope="module")
def policy():
    torch.manual_seed(0)
    p = fp.FlowPolicy(CFG)
    for q in p.parameters():
        q.requires_grad_(False)
    return p


def test_flow_batch_lies_on_the_line_and_targets_its_velocity():
    rng = np.random.default_rng(0)
    obs, act = rng.normal(size=(50, 6)), rng.normal(size=(50, 8))
    s, xt, t, target = fp.flow_batch(obs, act, 32, np.random.default_rng(1))
    # the same draws, written out: index, noise, pi0 time tau = 0.999 (1 - Beta(1.5, 1))
    r = np.random.default_rng(1)
    i = r.integers(0, 50, size=32)
    x0 = r.standard_normal((32, 8))
    tau = 0.999 * (1.0 - r.beta(1.5, 1.0, size=32))
    np.testing.assert_allclose(t, tau)
    np.testing.assert_allclose(xt, (1 - tau[:, None]) * x0 + tau[:, None] * act[i])
    np.testing.assert_allclose(target, act[i] - x0)
    np.testing.assert_allclose(s, obs[i])


def test_torch_sampler_equals_the_euler_walk_of_the_flow_matching_lesson(policy):
    obs = torch.randn(5, 6)
    w = torch.randn(5, CFG.dim)
    ours = policy.phi(obs, w).numpy()
    field = lambda x, t: policy.net(torch.as_tensor(x, dtype=torch.float32), t, obs).numpy()  # noqa: E731
    lesson = fields.euler(field, w.numpy(), CFG.euler_steps)
    np.testing.assert_allclose(ours, lesson, atol=1e-5)


def test_inversion_recovers_the_noise_and_refinement_respects_the_box(policy):
    obs, w = torch.randn(16, 6), torch.randn(16, CFG.dim)
    a = policy.phi(obs, w)
    w_inv = policy.invert(obs, a)
    assert (w_inv - w).abs().max() < 1e-3                 # the random small network is a contraction per step
    w_box, rms = policy.refine(obs, a, w_inv, bound=0.5, iters=50)
    assert w_box.abs().max() <= 0.5 + 1e-7
    _, rms_free = policy.refine(obs, a, w_inv, iters=50)
    assert rms_free.max() < 1e-3 and (rms >= rms_free - 1e-6).all()


def test_behavior_cloning_learns_a_state_dependent_chunk():
    """Data: chunk = (x, y) of the state repeated, plus noise 0.05. The sampler mean must follow the state."""
    rng = np.random.default_rng(0)
    obs = rng.uniform(-1, 1, size=(4000, 6))
    act = np.tile(obs[:, :2], 4) + 0.05 * rng.standard_normal((4000, 8))
    policy, log = fp.train_base(obs, act, CFG, steps=1500, batch=256, lr=2e-3, seed=0, device="cpu")
    test = torch.tensor(rng.uniform(-0.8, 0.8, size=(6, 6)), dtype=torch.float32)
    samples = torch.stack([policy.sample(test) for _ in range(64)])        # (64, 6, 8)
    err = (samples.mean(0) - test[:, :2].repeat(1, 4)).abs().max()
    assert err < 0.1 and log[-1]["loss"] < log[0]["loss"]


def test_noise_steering_stays_in_the_image_and_the_residual_is_bounded(policy, monkeypatch):
    for kind, bound in (("noise", 1.5), ("residual", 0.5)):
        sb = SteeredBatch(policy, "nominal", 6, kind, bound, seed=0, device="cpu")
        o = sb.reset([1, 2, 3, 4, 5, 6])
        y = torch.rand(6, CFG.dim) * 2 - 1
        a = sb.chunk(y)
        if kind == "noise":
            torch.testing.assert_close(a, policy.phi(o[:, :6], 1.5 * y))
            assert o.shape[1] == 7
        else:
            # the scene clips every command to [-1, 1]; clipping is 1-Lipschitz, so the executed chunks differ by <= beta
            assert ((a - sb.a_base.clamp(-1, 1)).abs() <= 0.5 + 1e-6).all() and a.abs().max() <= 1.0
            torch.testing.assert_close(o[:, 7:], sb.a_base)


def test_gae_equals_the_discounted_sum_of_td_errors():
    rng = np.random.default_rng(0)
    T, B, g, lam = 7, 3, 0.9, 0.8
    r, v, last = rng.normal(size=(T, B)), rng.normal(size=(T, B)), rng.normal(size=B)
    done = (rng.random((T, B)) < 0.25).astype(float)
    adv, ret = ppo.gae(r, v, done, last, g, lam)
    for b in range(B):
        vv = np.r_[v[:, b], last[b]]
        delta = [r[k, b] + g * (1 - done[k, b]) * vv[k + 1] - vv[k] for k in range(T)]
        for k in range(T):
            total, w = 0.0, 1.0
            for j in range(k, T):          # sum (g lam)^(j-k) delta_j until the episode ends
                total += w * delta[j]
                if done[j, b]:
                    break
                w *= g * lam
            assert math.isclose(adv[k, b], total, rel_tol=1e-10, abs_tol=1e-12)
    np.testing.assert_allclose(ret, adv + v)


def test_imported_ppo_loss_is_the_clipped_objective_on_policy():
    torch.manual_seed(0)
    new, old, adv = torch.randn(20, 1) * 0.3, torch.randn(20, 1) * 0.3, torch.randn(20)
    loss, _ = ppo_loss(new, old, old, adv, 0.2, is_clip=1.0)
    r = (new - old).exp().squeeze(1)
    hand = -torch.minimum(r * adv, r.clamp(0.8, 1.2) * adv).mean()
    torch.testing.assert_close(loss, hand)


def test_tanh_gaussian_log_prob_matches_torch_transformed_distribution():
    torch.manual_seed(0)       # float64: the inverse tanh of torch loses digits near +-1 in float32
    mu, log_std = torch.randn(10, 5, dtype=torch.float64), torch.randn(10, 5, dtype=torch.float64) * 0.5
    u = mu + log_std.exp() * torch.randn(10, 5, dtype=torch.float64)
    dist = torch.distributions.TransformedDistribution(
        torch.distributions.Normal(mu, log_std.exp()), [torch.distributions.TanhTransform()])
    torch.testing.assert_close(sac.tanh_gaussian_log_prob(u, mu, log_std), dist.log_prob(torch.tanh(u)).sum(-1),
                               atol=1e-8, rtol=1e-8)


def test_sac_target_is_the_soft_bellman_backup():
    torch.manual_seed(0)
    agent = sac.SAC(7, 4, sac.SACConfig(hidden=32, layers=2), "cpu")
    r, o2, d = torch.randn(9), torch.randn(9, 7), (torch.rand(9) < 0.3).float()
    torch.manual_seed(1)
    y = agent.critic_target(r, o2, d)
    torch.manual_seed(1)                     # the same actor sample, written out
    a2, logp2 = agent.actor(o2)
    q1, q2 = agent.target(o2, a2)
    hand = r + 0.99 * (1 - d) * (torch.min(q1, q2) - 0.1 * logp2)
    torch.testing.assert_close(y, hand, atol=1e-6, rtol=1e-6)


def test_sac_update_lowers_the_critic_loss_on_a_fixed_batch():
    torch.manual_seed(0)
    agent = sac.SAC(7, 4, sac.SACConfig(hidden=64, layers=2), "cpu")
    batch = (torch.randn(256, 7), torch.rand(256, 4) * 2 - 1, torch.randn(256), torch.randn(256, 7), torch.zeros(256))
    first = agent.update(*batch)["critic_loss"]
    for _ in range(200):
        last = agent.update(*batch)["critic_loss"]
    assert last < first


class _RunsCode:
    """An object whose pickle creates a file when it loads."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return open, (self.path, "w")


def test_load_policy_refuses_a_checkpoint_that_runs_code(tmp_path):
    from vla.flow_rl_steering.run import load_policy

    torch.save({"act_dim": 2, "method": "res_ppo", "extra": _RunsCode(tmp_path / "code_ran")}, tmp_path / "seed0.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_policy(tmp_path / "seed0.pt", "cpu")
    assert not (tmp_path / "code_ran").exists()
