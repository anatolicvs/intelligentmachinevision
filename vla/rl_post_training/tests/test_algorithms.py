"""GRPO, GDPO, the collapse count, the PPO loss and the rewards, on cases computed by hand (ours)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from vla.rl_post_training import algorithms as alg
from vla.rl_post_training import rewards

EPS = 1e-4


def test_grpo_hand_case():
    # totals 3, 1, 1, 3: mean 2, sample std sqrt(4/3) = 1.1547
    r = np.array([[[1, 1, 1], [1, 0, 0], [1, 0, 0], [1, 1, 1]]], float)
    a = alg.grpo_advantages(r, eps=EPS)
    s = math.sqrt(4 / 3)
    np.testing.assert_allclose(a[0], [1 / (s + EPS), -1 / (s + EPS), -1 / (s + EPS), 1 / (s + EPS)], rtol=1e-12)


def test_gdpo_toy_of_the_paper_section_2():
    # Two rollouts, two binary rewards. GRPO: totals (0, 1) and (0, 2) give the same advantages (-0.7071, 0.7071).
    one = np.array([[[0, 0], [0, 1]]], float)
    two = np.array([[[0, 0], [1, 1]]], float)
    for r in (one, two):
        np.testing.assert_allclose(alg.grpo_advantages(r, eps=0), [[-math.sqrt(0.5), math.sqrt(0.5)]], rtol=1e-12)
    # GDPO before the batch step: (0, 1) -> +-0.7071, (0, 2) -> +-1.4142
    np.testing.assert_allclose(alg.gdpo_advantages(one, eps=0, batch_norm=False), [[-math.sqrt(0.5), math.sqrt(0.5)]])
    np.testing.assert_allclose(alg.gdpo_advantages(two, eps=0, batch_norm=False), [[-math.sqrt(2), math.sqrt(2)]])


def test_gdpo_batch_normalization_hand_case():
    r = np.array([[[0, 0], [0, 1]], [[0, 0], [1, 1]]], float)
    a = alg.gdpo_advantages(r, eps=EPS)
    # each group's per-reward advantage carries eps: -+0.7071 and -+1.4142 up to eps
    pre = np.array([-0.5 / (math.sqrt(0.5) + EPS), 0.5 / (math.sqrt(0.5) + EPS),
                    -2 * 0.5 / (math.sqrt(0.5) + EPS), 2 * 0.5 / (math.sqrt(0.5) + EPS)])
    want = (pre - pre.mean()) / (pre.std(ddof=1) + EPS)
    np.testing.assert_allclose(a.reshape(-1), want, rtol=1e-12)
    assert abs(a.mean()) < 1e-12


def test_equal_rewards_give_zero_advantage():
    r = np.ones((2, 8, 3))
    assert np.all(alg.grpo_advantages(r, eps=EPS) == 0)
    assert np.all(alg.gdpo_advantages(r, eps=EPS) == 0)


def test_grpo_collapses_lifted_wrong_side_and_dropped_right_side_gdpo_keeps_them_apart():
    # SO-101 vectors (lift, side, place): a = (1, 0, 0) lifted but wrong side; b = (0, 1, 0) not lifted, right side.
    r = np.array([[[1, 1, 1], [1, 0, 0], [0, 1, 0], [1, 0, 0]]], float)
    a_grpo = alg.grpo_advantages(r, eps=EPS)[0]
    a_gdpo = alg.gdpo_advantages(r, eps=EPS, batch_norm=False)[0]
    assert a_grpo[1] == a_grpo[2] == a_grpo[3]            # totals 1, 1, 1
    # GDPO: lift (1, 1, 0, 1) has std 0.5, side (1, 0, 1, 0) has std 0.5774, so a and b differ
    s_l, s_s = np.std([1, 1, 0, 1], ddof=1) + EPS, np.std([1, 0, 1, 0], ddof=1) + EPS
    a_place = (0 - 0.25) / (np.std([1, 0, 0, 0], ddof=1) + EPS)
    assert a_gdpo[1] == pytest.approx(0.25 / s_l - 0.5 / s_s + a_place)
    assert a_gdpo[2] == pytest.approx(-0.75 / s_l + 0.5 / s_s + a_place)
    c = alg.collapse_counts(r, eps=EPS)
    # 6 pairs; the pair (a, a) has equal vectors; GRPO merges (a, b) twice, GDPO never
    assert c["pairs_with_different_rewards"] == 5
    assert c["pairs_same_advantage_grpo"] == 2 and c["pairs_same_advantage_gdpo"] == 0
    assert (c["distinct_reward_vectors"], c["distinct_advantages_grpo"], c["distinct_advantages_gdpo"]) == (3, 2, 3)


def test_gdpo_also_merges_a_symmetric_group():
    # a = (1, 0, 0), b = (0, 1, 0), two (1, 1, 1): lift and side have the same spread, so a and b tie under GDPO too
    r = np.array([[[1, 0, 0], [0, 1, 0], [1, 1, 1], [1, 1, 1]]], float)
    c = alg.collapse_counts(r, eps=EPS)
    assert c["pairs_same_advantage_grpo"] == 1 and c["pairs_same_advantage_gdpo"] == 1


def test_clip_schedule_runs_from_base_to_clip():
    s = alg.clip_schedule(20, 0.1, 1e-3, 3.0)
    assert s[0] == pytest.approx(1e-3) and s[-1] == pytest.approx(0.1)
    assert np.all(np.diff(s) > 0)


def _loss(new, prox, mu, adv, clip=0.2, is_clip=1.0):
    t = lambda x: torch.tensor(x, dtype=torch.float64).reshape(1, 1)  # noqa: E731
    return alg.ppo_loss(t(new), t(prox), t(mu), torch.tensor([adv], dtype=torch.float64), clip, is_clip)


def test_ppo_on_policy_is_minus_the_advantage():
    loss, st = _loss(0.3, 0.3, 0.3, 2.0)
    assert float(loss) == pytest.approx(-2.0)
    assert st["is_weight_mean"] == pytest.approx(1.0) and st["clip_frac"] == 0.0


def test_ppo_clip_positive_and_negative_advantage():
    # ratio 1.5 with A = +1: clipped at 1.2. ratio 0.5 with A = -1: min(-0.5, -0.8) = -0.8.
    loss, st = _loss(math.log(1.5), 0.0, 0.0, 1.0)
    assert float(loss) == pytest.approx(-1.2)
    assert st["clip_frac"] == 1.0
    loss, _ = _loss(math.log(0.5), 0.0, 0.0, -1.0)
    assert float(loss) == pytest.approx(0.8)
    # ratio 1.1 with A = +1 is inside the clip range
    loss, _ = _loss(math.log(1.1), 0.0, 0.0, 1.0)
    assert float(loss) == pytest.approx(-1.1)


def test_truncated_importance_weight_of_a_stale_sample():
    # pi_prox / mu = 3 -> truncated to 1; = 0.5 -> 0.5. On the ratio pi_new / pi_prox = 1: loss = -w * A.
    loss, st = _loss(math.log(3.0), math.log(3.0), 0.0, 1.0)
    assert float(loss) == pytest.approx(-1.0) and st["is_truncated_frac"] == 1.0
    loss, st = _loss(math.log(0.5), math.log(0.5), 0.0, 1.0)
    assert float(loss) == pytest.approx(-0.5) and st["is_truncated_frac"] == 0.0


def test_ppo_gradient_moves_logp_toward_positive_advantage():
    new = torch.zeros(4, 2, requires_grad=True, dtype=torch.float64)
    zeros = torch.zeros(4, 2, dtype=torch.float64)
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    loss, _ = alg.ppo_loss(new, zeros, zeros, adv, 0.2, 1.0)
    loss.backward()
    assert torch.all(new.grad[:2] < 0) and torch.all(new.grad[2:] > 0)     # gradient descent raises rows 0, 1


@pytest.mark.parametrize("cube,nearest,success,want", [
    ([0.25, 0.09, 0.15], "left", True, (1, 1, 1)),
    ([0.25, -0.08, 0.15], "right", False, (1, 0, 0)),
    ([0.30, 0.02, 0.012], "left", False, (0, 1, 0)),
    ([0.30, -0.02, 0.012], "right", False, (0, 0, 0)),
    ([0.25, 0.02, 0.15], "left", False, (1, 1, 0)),
])
def test_reward_components(cube, nearest, success, want):
    out = {"goal": "left", "cube": cube, "nearest": nearest, "success": success}
    assert tuple(rewards.vector(out).astype(int)) == want
