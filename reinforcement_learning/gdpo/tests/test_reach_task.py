"""Tests of the arm reach task and of the experiment helpers (reach_task.py, experiment.py)."""

from __future__ import annotations

import numpy as np

from gdpo import experiment as E
from gdpo import reach_task as R


def test_forward_kinematics_hand_values():
    np.testing.assert_allclose(R.hand(np.array([0.0, 0.0])), [R.L1 + R.L2, 0.0], atol=1e-12)
    np.testing.assert_allclose(R.hand(np.array([np.pi / 2, 0.0])), [0.0, R.L1 + R.L2], atol=1e-12)
    np.testing.assert_allclose(R.hand(np.array([0.0, np.pi / 2])), [R.L1, R.L2], atol=1e-12)


def test_jacobian_equals_finite_differences():
    q = np.array([0.3, 1.1])
    h = 1e-6
    fd = np.stack([(R.hand(q + h * e) - R.hand(q - h * e)) / (2 * h) for e in np.eye(2)], -1)
    np.testing.assert_allclose(R.jacobian(q), fd, atol=1e-8)


def test_damped_pseudo_inverse_moves_the_hand_toward_the_target():
    rng = np.random.default_rng(0)
    q0, target = R.sample_starts(rng, 50)
    dq = R.damped_pinv_times(q0, target - R.hand(q0))
    before = np.linalg.norm(target - R.hand(q0), axis=-1)
    after = np.linalg.norm(target - R.hand(q0 + 0.1 * dq), axis=-1)
    assert (after < before).mean() > 0.95


def _log_prob(theta, q0, target, noises):
    """log pi(trajectory | theta) up to a constant, for the joint steps that the noises of the rollout produced."""
    k = 1 / (1 + np.exp(-theta))
    q = q0.copy()
    total = 0.0
    dqs = []
    for t in range(len(theta)):  # the path of the rollout: fixed by its dq, which do not depend on theta here
        d = R.damped_pinv_times(q, target - R.hand(q))
        dq = noises["k"][t] * d + R.SIGMA * noises["eps"][t]
        dqs.append((d, dq))
        q = q + dq
    for t, (d, dq) in enumerate(dqs):
        total += -np.sum((dq - k[t] * d) ** 2) / (2 * R.SIGMA**2)
    return total


def test_score_function_equals_finite_difference_of_log_prob():
    theta = np.linspace(-1.0, 1.0, R.T)
    q0, target = R.sample_starts(np.random.default_rng(1), 1)
    ro = R.rollout(theta, q0, target, 1, np.random.default_rng(2))
    eps = np.random.default_rng(2).standard_normal((R.T, 1, 1, 2))[:, 0, 0]  # the same draws as the rollout
    noises = {"k": 1 / (1 + np.exp(-theta)), "eps": eps}
    h = 1e-6
    fd = []
    for t in range(R.T):
        e = np.zeros(R.T)
        e[t] = h
        fd.append((_log_prob(theta + e, q0[0], target[0], noises) - _log_prob(theta - e, q0[0], target[0], noises))
                  / (2 * h))
    np.testing.assert_allclose(ro.score[0, 0], fd, rtol=1e-5, atol=1e-6)


def test_rewards_have_the_documented_meaning():
    rng = np.random.default_rng(3)
    q0, target = R.sample_starts(rng, 20)
    ro = R.rollout(np.zeros(R.T), q0, target, 4, rng, effort_scale=2.0)
    np.testing.assert_array_equal(ro.rewards[..., 0], (ro.final_error < R.SUCCESS_RADIUS).astype(float))
    assert set(np.unique(ro.rewards[..., 1])) <= {0.0, 1.0}
    np.testing.assert_allclose(ro.rewards[..., 2], -2.0 * ro.effort_raw)


def test_conditioned_setting_pays_limit_and_efficiency_only_on_success():
    rng = np.random.default_rng(4)
    q0, target = R.sample_starts(rng, 30)
    ro = R.rollout(np.zeros(R.T), q0, target, 8, rng)
    r = E.shaped_rewards(ro, E.SETTINGS["conditioned"])
    fail = ro.rewards[..., 0] == 0
    assert fail.any() and (~fail).any()
    np.testing.assert_array_equal(r[..., 1:][fail], 0.0)
    np.testing.assert_allclose(r[..., 2][~fail], np.exp(-ro.effort_raw[~fail] / E.EFFICIENCY_SCALE))


def test_binary_setting_thresholds_the_effort():
    rng = np.random.default_rng(5)
    q0, target = R.sample_starts(rng, 10)
    ro = R.rollout(np.zeros(R.T), q0, target, 4, rng)
    r = E.shaped_rewards(ro, E.SETTINGS["binary"])
    np.testing.assert_array_equal(r[..., 2], (ro.effort_raw <= 8.0).astype(float))


def test_diagnostics_count_zero_groups_and_distinct_values():
    rewards = np.array([[[1, 0], [1, 0], [1, 0]], [[1, 0], [0, 1], [0, 0]]], float)
    adv = np.array([[0.0, 0.0, 0.0], [1.0, -0.5, -0.5]])
    d = E.diagnostics(rewards, adv)
    assert d["zero_adv_groups"] == 0.5
    assert d["distinct_per_group"] == 1.5


def test_one_short_run_is_deterministic(monkeypatch):
    monkeypatch.setattr(E, "UPDATES", 3)
    a = E.run(("gdpo", "weights", 0))
    b = E.run(("gdpo", "weights", 0))
    assert a["test"] == b["test"] and a["gains"] == b["gains"]
    assert 0.0 <= a["test"]["success"] <= 1.0
