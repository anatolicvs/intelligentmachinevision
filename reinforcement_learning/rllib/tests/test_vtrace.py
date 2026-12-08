"""Tests of vtrace.py against the IMPALA paper (arXiv 1802.01561) and against RLlib's own V-trace.

Run from the repository root with the lesson environment:
  env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD $IMV_DATA/rllib/venv/bin/python -m pytest -q reinforcement_learning/rllib
"""

from __future__ import annotations

import numpy as np
import pytest

from reinforcement_learning.rllib import vtrace as V


def test_eq1_equals_remark1_recursion():
    b = V.toy_batch(T=7, B=4, seed=3, lag=0.8)
    for bars in [(1.0, 1.0, 1.0), (2.0, 1.0, 1.5), (None, None, None), (0.5, 0.3, 0.7)]:
        vs1, adv1 = V.vtrace_eq1(**b, rho_bar=bars[0], c_bar=bars[1], rho_bar_pg=bars[2])
        vs2, adv2 = V.vtrace_recursive(**b, rho_bar=bars[0], c_bar=bars[1], rho_bar_pg=bars[2])
        np.testing.assert_allclose(vs1, vs2, atol=1e-12)
        np.testing.assert_allclose(adv1, adv2, atol=1e-12)


def test_on_policy_vtrace_is_n_step_return():
    # Section 4.1: with pi = mu and rho_bar, c_bar >= 1, v_s is the on-policy n-step Bellman target.
    b = V.toy_batch(T=6, B=3, seed=1)
    b["log_rhos"] = np.zeros_like(b["log_rhos"])
    vs, _ = V.vtrace_recursive(**b)
    np.testing.assert_allclose(vs, V.n_step_return(b["discounts"], b["rewards"], b["bootstrap"]), atol=1e-12)


def test_terminal_step_cuts_the_trace():
    # discounts[t] = 0 at a terminal step: v_t no longer depends on what comes after t.
    b = V.toy_batch(T=5, B=3, seed=2)
    t = 5 // 2
    vs_a, _ = V.vtrace_recursive(**b)
    b2 = {k: v.copy() for k, v in b.items()}
    b2["rewards"][t + 1:, 0] += 10.0
    b2["bootstrap"][0] += 10.0
    vs_b, _ = V.vtrace_recursive(**b2)
    np.testing.assert_allclose(vs_a[: t + 1, 0], vs_b[: t + 1, 0], atol=1e-12)


def test_hand_values_one_step():
    # T = 1: v_0 = V0 + rho (r + gamma V1 - V0); A_0 = rho_pg (r + gamma V1 - V0) with v_1 = V1 (bootstrap).
    vs, adv = V.vtrace_eq1([[np.log(3.0)]], [[0.5]], [[1.0]], [[2.0]], [4.0], rho_bar=1.0, rho_bar_pg=2.0)
    assert vs[0, 0] == pytest.approx(2.0 + 1.0 * (1.0 + 0.5 * 4.0 - 2.0))
    assert adv[0, 0] == pytest.approx(2.0 * (1.0 + 0.5 * 4.0 - 2.0))


def test_clipped_weights():
    rho, c, pg = V.clipped_weights(np.log([[0.5, 1.0, 4.0]]), rho_bar=2.0, c_bar=1.0, rho_bar_pg=None)
    np.testing.assert_allclose(rho, [[0.5, 1.0, 2.0]])
    np.testing.assert_allclose(c, [[0.5, 1.0, 1.0]])
    np.testing.assert_allclose(pg, [[0.5, 1.0, 4.0]])


def test_shape_checks():
    b = V.toy_batch()
    with pytest.raises(ValueError):
        V.vtrace_eq1(b["log_rhos"], b["discounts"][:-1], b["rewards"], b["values"], b["bootstrap"])
    with pytest.raises(ValueError):
        V.vtrace_eq1(b["log_rhos"], b["discounts"], b["rewards"], b["values"], b["bootstrap"][:-1])


@pytest.mark.parametrize("rho_bar,pg_bar", [(1.0, 1.0), (2.0, 1.5)])
def test_matches_rllib_vtrace_torch(rho_bar, pg_bar):
    torch = pytest.importorskip("torch")
    vt = pytest.importorskip("ray.rllib.algorithms.impala.torch.vtrace_torch_v2")
    b = V.toy_batch(T=8, B=5, seed=7, lag=0.6)
    behaviour = np.random.default_rng(0).normal(-1.0, 0.3, b["log_rhos"].shape)
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)  # noqa: E731
    vs_r, adv_r = vt.vtrace_torch(
        target_action_log_probs=t(behaviour + b["log_rhos"]), behaviour_action_log_probs=t(behaviour),
        discounts=t(b["discounts"]), rewards=t(b["rewards"]), values=t(b["values"]),
        bootstrap_values=t(b["bootstrap"]), clip_rho_threshold=rho_bar, clip_pg_rho_threshold=pg_bar)
    # RLlib fixes c_bar at 1.0 (vtrace_torch_v2.py:139 at ray-2.61.0).
    vs, adv = V.vtrace_eq1(**b, rho_bar=rho_bar, c_bar=1.0, rho_bar_pg=pg_bar)
    np.testing.assert_allclose(vs_r.numpy(), vs, atol=1e-10)
    np.testing.assert_allclose(adv_r.numpy(), adv, atol=1e-10)
