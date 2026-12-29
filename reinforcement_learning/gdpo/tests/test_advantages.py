"""Tests of advantages.py and advantages_torch.py against the GDPO paper (arXiv 2601.05242v1) and hand computations.

Run from the repository root:  PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q reinforcement_learning/gdpo
"""

from __future__ import annotations

import math
import statistics

import numpy as np
import pytest

from gdpo import advantages as A
from gdpo.collapse import PAPER_FIGURE3

R2 = math.sqrt(0.5)  # 0.7071...: the toy numbers of Figure 2


def groups2(*totals_or_pairs):
    """Groups of 2 rollouts with 2 rewards from (r1 of rollout 1, r2 of rollout 1, r1 of rollout 2, r2 of rollout 2)."""
    return np.array([[[a, b], [c, d]] for a, b, c, d in totals_or_pairs], float)


# --- Section 2 and Figure 2: the toy with 2 rollouts and 2 binary rewards ---------------------------------------


def test_grpo_toy_values_figure2():
    # totals (0,1), (0,2), (1,2) -> (-0.7071, 0.7071); totals (0,0), (1,1), (2,2) -> (0, 0)  [Section 2]
    g = groups2((0, 0, 1, 0), (0, 0, 1, 1), (1, 0, 1, 1), (0, 0, 0, 0), (1, 0, 0, 1), (1, 1, 1, 1))
    adv = A.grpo_advantages(g, eps=0.0)
    np.testing.assert_allclose(adv[:3], [[-R2, R2]] * 3, atol=1e-12)
    np.testing.assert_allclose(adv[3:], 0.0, atol=1e-12)


def test_grpo_without_std_toy_values_section2():
    # "(0,1) and (0,2) now yield distinct advantages of (-0.5, 0.5) and (-1.0, 1.0)"  [Section 2]
    adv = A.grpo_advantages(groups2((0, 0, 1, 0), (0, 0, 1, 1)), scale=False)
    np.testing.assert_allclose(adv, [[-0.5, 0.5], [-1.0, 1.0]], atol=1e-12)


def test_gdpo_toy_values_figure2():
    # (0,1) -> (-0.7071, 0.7071); (0,2) -> (-1.4142, 1.4142)  [Section 3.1]; every split of (1,1) -> (0, 0)  [Fig. 2]
    g = groups2((0, 0, 1, 0), (0, 0, 1, 1), (1, 0, 0, 1), (0, 1, 1, 0), (1, 0, 1, 0), (0, 1, 0, 1), (1, 0, 1, 1))
    adv = A.gdpo_advantages(g, eps=0.0, batch_norm=False)
    np.testing.assert_allclose(adv[0], [-R2, R2], atol=1e-12)
    np.testing.assert_allclose(adv[1], [-2 * R2, 2 * R2], atol=1e-12)
    np.testing.assert_allclose(adv[2:6], 0.0, atol=1e-12)  # the four splits of the totals (1, 1)
    np.testing.assert_allclose(adv[6], [-R2, R2], atol=1e-12)  # totals (1, 2)


def test_toy_counts_2_and_3_figure2():
    assert A.distinct_advantage_groups("grpo", 2, 2) == 2
    assert A.distinct_advantage_groups("gdpo", 2, 2) == 3
    assert A.distinct_advantage_groups("grpo_no_std", 2, 2) == 3


def test_trl_epsilon_changes_the_toy_value():
    # The TRL code divides by std + 1e-4 (grpo_trainer.py:1266): 0.5 / (0.70711 + 1e-4)
    adv = A.grpo_advantages(groups2((0, 0, 1, 0)))
    np.testing.assert_allclose(adv[0, 1], 0.5 / (R2 + 1e-4), rtol=1e-12)
    assert adv[0, 1] < R2


def test_sample_std_not_population_std():
    # ddof=0 would give (-1, 1) for (0, 1); the paper prints 0.7071
    assert A.group_normalize(np.array([0.0, 1.0]), eps=0.0)[1] == pytest.approx(R2)
    assert A.group_normalize(np.array([0.0, 1.0]), eps=0.0, ddof=0)[1] == pytest.approx(1.0)


# --- Hand-computed cases --------------------------------------------------------------------------------------


def test_hand_computed_three_rollouts():
    # r1 = (1, 0, 0), r2 = (0.5, 0.5, 2); sums (1.5, 0.5, 2.0), mean 4/3, sample variance 7/12
    r = np.array([[[1.0, 0.5], [0.0, 0.5], [0.0, 2.0]]])
    s = math.sqrt(7 / 12)
    np.testing.assert_allclose(A.grpo_advantages(r, eps=0.0)[0], [1 / 6 / s, -5 / 6 / s, 2 / 3 / s], rtol=1e-12)
    # A1 = (2, -1, -1)/sqrt(3), A2 = (-1, -1, 2)/sqrt(3); sum (1, -2, 1)/sqrt(3), whose sample std is 1
    k = 1 / math.sqrt(3)
    np.testing.assert_allclose(A.gdpo_reward_advantages(r, eps=0.0)[0], [[2 * k, -k], [-k, -k], [-k, 2 * k]], rtol=1e-12)
    np.testing.assert_allclose(A.gdpo_advantages(r, eps=0.0, batch_norm=False)[0], [k, -2 * k, k], rtol=1e-12)
    np.testing.assert_allclose(A.gdpo_advantages(r, eps=0.0)[0], [k, -2 * k, k], rtol=1e-12)


def test_weights_eq7_hand_computed():
    r = np.array([[[1.0, 0.5], [0.0, 0.5], [0.0, 2.0]]])
    k = 1 / math.sqrt(3)
    a = A.gdpo_advantages(r, weights=[1.0, 0.25], eps=0.0, batch_norm=False)[0]
    np.testing.assert_allclose(a, [2 * k - 0.25 * k, -k - 0.25 * k, -k + 0.5 * k], rtol=1e-12)
    # GRPO weights the raw rewards (Section 3.2): sums (1.125, 0.125, 0.5)
    x = np.array([1.125, 0.125, 0.5])
    np.testing.assert_allclose(A.grpo_advantages(r, weights=[1.0, 0.25], eps=0.0)[0],
                               (x - x.mean()) / x.std(ddof=1), rtol=1e-12)


def test_against_plain_python_loops():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(5, 6, 3)) * [1.0, 10.0, 0.1]
    w = [1.0, 0.5, 2.0]
    eps = 1e-4
    grpo, a_sum = [], []
    for b in range(5):
        tot = [sum(wk * r[b, j, k] for k, wk in enumerate(w)) for j in range(6)]
        m, s = statistics.mean(tot), statistics.stdev(tot)
        grpo.append([(t - m) / (s + eps) for t in tot])
        per = []
        for k in range(3):
            col = list(r[b, :, k])
            mk, sk = statistics.mean(col), statistics.stdev(col)
            per.append([(c - mk) / (sk + eps) for c in col])
        a_sum.append([sum(w[k] * per[k][j] for k in range(3)) for j in range(6)])
    flat = [x for row in a_sum for x in row]
    m, s = statistics.mean(flat), statistics.stdev(flat)
    gdpo = [[(x - m) / (s + eps) for x in row] for row in a_sum]
    np.testing.assert_allclose(A.grpo_advantages(r, w), grpo, rtol=1e-10)
    np.testing.assert_allclose(A.gdpo_advantages(r, w, batch_norm=False), a_sum, rtol=1e-10)
    np.testing.assert_allclose(A.gdpo_advantages(r, w), gdpo, rtol=1e-10)


# --- Figure 3: the collapse, counted exhaustively ------------------------------------------------------------


@pytest.mark.parametrize("method", ["grpo", "grpo_no_std", "gdpo"])
def test_figure3_by_rollouts(method):
    paper = PAPER_FIGURE3["by_rollouts"][method]
    assert [A.distinct_advantage_groups(method, g, 2) for g in range(2, 2 + len(paper))] == paper


@pytest.mark.parametrize("method", ["grpo", "grpo_no_std", "gdpo"])
def test_figure3_by_rewards(method):
    paper = PAPER_FIGURE3["by_rewards"][method]
    assert [A.distinct_advantage_groups(method, 4, n) for n in range(2, 2 + len(paper))] == paper


def test_grpo_no_std_count_is_triangular():
    # Totals in {0, 1, 2}; the centered vector forgets a common shift: C(G + 1, 2) classes
    assert all(A.distinct_advantage_groups("grpo_no_std", g, 2) == math.comb(g + 1, 2) for g in range(2, 17))
    assert all(A.distinct_advantage_groups("grpo_no_std", 4, n) == math.comb(n + 3, 3) for n in range(2, 9))


@pytest.mark.parametrize("g,n", [(2, 2), (3, 2), (4, 2), (5, 2), (3, 3), (4, 3)])
@pytest.mark.parametrize("method", ["grpo", "grpo_no_std", "gdpo"])
def test_multiset_count_equals_bruteforce(method, g, n):
    assert A.distinct_advantage_groups(method, g, n) == A.distinct_advantage_groups_bruteforce(method, g, n)


def test_count_does_not_depend_on_rounding():
    for method in ("grpo", "gdpo"):
        assert A.distinct_advantage_groups(method, 6, 2, decimals=6) == A.distinct_advantage_groups(method, 6, 2, decimals=10)


def test_batch_norm_keeps_the_count():
    # Eq. 6 is one affine map for the whole batch: it cannot merge or split groups (Figure 2 caption)
    groups = A.binary_reward_groups(5, 2)
    before = {r.tobytes() for r in A._signature(A.gdpo_advantages(groups, eps=0.0, batch_norm=False), 6)}
    after = A.gdpo_advantages(groups, eps=0.0)
    scale = A.gdpo_advantages(groups, eps=0.0, batch_norm=False).std(ddof=1)
    assert len({r.tobytes() for r in A._signature(after * scale, 6)}) == len(before)


@pytest.mark.parametrize("g,n", [(2, 2), (4, 2), (8, 2), (11, 2), (4, 3), (4, 4)])
def test_gdpo_never_merges_what_grpo_separates(g, n):
    res = A.gdpo_refines_grpo(g, n)
    assert res["gdpo_classes_merging_grpo_classes"] == 0
    assert res["gdpo_classes"] > res["grpo_classes"]


# --- Section 3.1, the example of three rollouts ---------------------------------------------------------------


def test_section31_example_gives_zero_not_nonzero():
    # Paper: total (1,1,1) "may arise from ... r1 = (1,1,0) or r2 = (0,0,1), for which GDPO would yield non-zero
    # advantages". With two binary rewards and a constant total, r2 = c - r1, so A2 = -A1: the sum is 0.
    r = np.stack([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], -1)[None]
    np.testing.assert_allclose(A.gdpo_advantages(r, eps=0.0, batch_norm=False), 0.0, atol=1e-12)


@pytest.mark.parametrize("g", range(2, 8))
def test_two_binary_rewards_constant_total_always_zero(g):
    for grp in A.binary_reward_groups(g, 2):
        if np.ptp(grp.sum(-1)) == 0:
            np.testing.assert_allclose(A.gdpo_advantages(grp[None], eps=0.0, batch_norm=False), 0.0, atol=1e-12)


def test_three_rewards_constant_total_can_be_nonzero():
    # r1 = (1,1,0,0), r2 = (0,0,1,0), r3 = (0,0,0,1): total (1,1,1,1), GRPO 0, GDPO not 0
    r = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)[None]
    np.testing.assert_allclose(A.grpo_advantages(r, eps=0.0), 0.0, atol=1e-12)
    x = math.sqrt(3) / 2 - 1.0  # A1 = +-sqrt(3)/2, A2 + A3 = -1 or +1
    np.testing.assert_allclose(A.gdpo_advantages(r, eps=0.0, batch_norm=False)[0], [x, x, -x, -x], atol=1e-12)


# --- Invariances ------------------------------------------------------------------------------------------------


def _rand(seed=1, shape=(6, 8, 3)):
    return np.random.default_rng(seed).normal(size=shape)


def test_gdpo_invariant_to_scale_and_shift_of_each_reward():
    r = _rand()
    r2 = r * np.array([100.0, 0.01, 3.0]) + np.array([-5.0, 7.0, 0.3])
    np.testing.assert_allclose(A.gdpo_advantages(r, eps=0.0), A.gdpo_advantages(r2, eps=0.0), atol=1e-10)


def test_grpo_not_invariant_to_scale_of_one_reward():
    r = _rand()
    r2 = r * np.array([100.0, 1.0, 1.0])
    assert np.abs(A.grpo_advantages(r, eps=0.0) - A.grpo_advantages(r2, eps=0.0)).max() > 0.5
    # GRPO with the scaled reward follows reward 1 alone: correlation near 1
    c = np.corrcoef(A.grpo_advantages(r2, eps=0.0).ravel(), A.grpo_advantages(r2[..., :1], eps=0.0).ravel())[0, 1]
    assert c > 0.999


def test_grpo_invariant_to_common_scale_and_any_shift():
    r = _rand()
    np.testing.assert_allclose(A.grpo_advantages(r, eps=0.0), A.grpo_advantages(4.0 * r + [1.0, -2.0, 9.0], eps=0.0),
                               atol=1e-10)


def test_negative_scale_flips_the_reward():
    r = _rand()
    flip = r * np.array([1.0, -2.0, 1.0])
    np.testing.assert_allclose(A.gdpo_advantages(flip, eps=0.0), A.gdpo_advantages(r, [1, -1, 1], eps=0.0), atol=1e-10)


def test_duplicate_reward_equals_weight_two():
    r = _rand()
    dup = np.concatenate([r, r[..., 1:2]], -1)
    np.testing.assert_allclose(A.gdpo_advantages(dup), A.gdpo_advantages(r, [1, 2, 1]), atol=1e-12)


def test_gdpo_single_reward_is_batch_normalized_grpo():
    # Upstream applies GDPO only for 2 or more rewards (grpo_trainer.py:1222); for one reward it differs only by Eq. 6
    r = _rand(shape=(6, 8, 1))
    np.testing.assert_allclose(A.gdpo_advantages(r), A.batch_normalize(A.grpo_advantages(r)), atol=1e-12)


def test_group_means_are_zero():
    r = _rand()
    for m in A.METHODS:
        np.testing.assert_allclose(A.advantages(m, r).mean(-1), 0.0, atol=1e-12)


def test_eq6_mean_subtraction_has_no_effect():
    r = _rand()
    a_sum = A.gdpo_advantages(r, batch_norm=False)
    assert abs(a_sum.mean()) < 1e-12
    np.testing.assert_allclose(A.gdpo_advantages(r), a_sum / (a_sum.std(ddof=1) + A.EPS), atol=1e-12)


def test_batch_norm_keeps_the_scale_fixed_as_rewards_grow():
    rng = np.random.default_rng(3)
    stds_no_bn, stds_bn = [], []
    for n in (1, 2, 4, 8, 16):
        r = rng.normal(size=(64, 16, n))
        stds_no_bn.append(A.gdpo_advantages(r, batch_norm=False).std(ddof=1))
        stds_bn.append(A.gdpo_advantages(r).std(ddof=1))
    np.testing.assert_allclose(stds_bn, 1.0, atol=1e-3)
    # independent rewards: the std of A_sum grows near sqrt(n)
    np.testing.assert_allclose(stds_no_bn, np.sqrt([1, 2, 4, 8, 16]), rtol=0.1)


# --- Edge cases -------------------------------------------------------------------------------------------------


def test_zero_std_group_gives_zero_not_nan():
    r = np.zeros((2, 4, 2))
    r[1, :, 0] = [0, 1, 0, 1]
    for eps in (0.0, A.EPS):
        for m in A.METHODS:
            adv = A.advantages(m, r, eps=eps)
            assert np.isfinite(adv).all()
            np.testing.assert_allclose(adv[0], 0.0, atol=1e-12)


def test_constant_nonzero_rewards_round_to_tiny_values():
    # mean([0.1, 0.1, 0.1]) is not exactly 0.1 in floating point: 0 / 1e-4 becomes 1.4e-17 / 1e-4
    adv = A.grpo_advantages(np.full((1, 3, 1), 0.1))
    assert np.abs(adv).max() < 1e-12


def test_nan_reward_counts_as_zero():
    r = _rand()
    r_nan = r.copy()
    r_nan[0, 2, 1] = np.nan
    r_zero = r.copy()
    r_zero[0, 2, 1] = 0.0
    for m in A.METHODS:
        np.testing.assert_allclose(A.advantages(m, r_nan), A.advantages(m, r_zero), atol=1e-12)


def test_inf_reward_breaks_grpo_but_not_gdpo():
    # nansum keeps +inf (GRPO path); nan_to_num turns it into the largest float (GDPO path)
    r = _rand()
    r[0, 0, 0] = np.inf
    with np.errstate(invalid="ignore", over="ignore"):
        assert np.isnan(A.grpo_advantages(r)[0]).all()
        g = A.gdpo_advantages(r)
    assert np.isfinite(g[1:]).all()


def test_one_rollout_is_refused():
    with pytest.raises(ValueError):
        A.grpo_advantages(np.zeros((3, 1, 2)))
    with pytest.raises(ValueError):
        A.gdpo_advantages(np.zeros((3, 1, 2)), weights=[1.0])


def test_conditioned_reward_eq8():
    np.testing.assert_array_equal(A.conditioned_reward([1, 1, 0, 1], [1, 0, 1, 0.5], 1.0), [1, 0, 0, 0])


# --- The verl form of Eq. 6 (token-weighted whitening) ------------------------------------------------------------


def test_verl_whitening_equal_lengths_differs_only_by_bessel_factor():
    r = _rand(shape=(4, 4, 2))
    L = 7
    trl = A.gdpo_advantages(r, eps=0.0)
    verl = A.gdpo_advantages(r, eps=0.0, token_counts=np.full((4, 4), L))
    m = 16
    np.testing.assert_allclose(verl, trl * math.sqrt((m / (m - 1)) / ((L * m) / (L * m - 1))), rtol=1e-6)


def test_verl_whitening_shifts_when_lengths_differ():
    r = _rand(shape=(4, 4, 2))
    lengths = np.where(A.gdpo_advantages(r, batch_norm=False) < 0, 900, 100)  # long answers are the bad ones
    verl = A.gdpo_advantages(r, token_counts=lengths)
    assert abs((verl * lengths).sum() / lengths.sum()) < 1e-9  # token-weighted mean 0
    assert verl.mean() > 0.3  # per-rollout mean moves up: every rollout gets a positive shift


# --- The torch variant ----------------------------------------------------------------------------------------------


def test_torch_equals_numpy():
    torch = pytest.importorskip("torch")
    from gdpo import advantages_torch as T

    r = _rand(seed=5, shape=(5, 6, 3)) * [1.0, 30.0, 0.2]
    r[1, 2, 0] = np.nan
    r[2] = 1.0  # a group with zero std
    w = [1.0, 0.5, 2.0]
    t = torch.tensor(r, dtype=torch.float64)
    for eps in (0.0, 1e-4):
        np.testing.assert_allclose(T.grpo_advantages(t, w, eps=eps).numpy(), A.grpo_advantages(r, w, eps=eps), atol=1e-12)
        np.testing.assert_allclose(T.grpo_advantages(t, w, eps=eps, scale=False).numpy(),
                                   A.grpo_advantages(r, w, eps=eps, scale=False), atol=1e-12)
        np.testing.assert_allclose(T.gdpo_advantages(t, w, eps=eps).numpy(), A.gdpo_advantages(r, w, eps=eps), atol=1e-12)
        np.testing.assert_allclose(T.gdpo_advantages(t, w, eps=eps, batch_norm=False).numpy(),
                                   A.gdpo_advantages(r, w, eps=eps, batch_norm=False), atol=1e-12)
