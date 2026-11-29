"""Tests of the offline RL lesson. Each test checks one statement of the Colab or the slides.

Run from reinforcement_learning/:  pixi run --frozen python -m pytest -q offline_rl/tests
Slides: offline_rl/offline_rl_tutorial_slides.pdf (S = slide). Notebook: offline_rl/offline_rl_tutorial.ipynb (C = cell).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from offline_rl import algorithms as A
from offline_rl.gridworld import GridEnv, spec_from_string, tutorial_env

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def setup():
    env = tutorial_env(seed=0)
    return env, A.q_iteration(env, num_itrs=100)


def test_spec_string_and_api():
    """C0: 'SOO\\\\O#R\\\\' is a 2 x 3 grid; reward on R; a wall keeps the agent in place."""
    env = GridEnv(spec_from_string("SOO\\O#R\\"), teps=0.0)
    assert (env.gs.width, env.gs.height, env.num_states, env.num_actions) == (3, 2, 6, 5)
    assert env.initial_state_distribution() == {0: 1.0}
    assert env.reward(5, 0, 5) == 1.0 and env.reward(0, 0, 0) == 0.0
    assert np.allclose(env.transition_matrix().sum(axis=2), 1.0)


def test_q_iteration_reaches_the_fixed_point(setup):
    """C8: tabular Q-iteration converges; V* at the reward tile is 1 / (1 - gamma) = 20."""
    env, q_star = setup
    assert np.max(np.abs(A.q_backup_sparse(env, q_star) - q_star)) < 0.2  # 100 sweeps, gamma = 0.95
    assert np.max(q_star) == pytest.approx(1 / (1 - 0.95), rel=0.01)


def test_exact_policy_evaluation_matches_q_star(setup):
    """S36: V^pi = (I - gamma P^pi)^-1 r. For the greedy policy of Q*, it equals max_a Q*(start, a)."""
    env, q_star = setup
    start = next(iter(env.initial_state_distribution()))
    assert A.policy_return(env, A.compute_policy_deterministic(q_star)) == pytest.approx(q_star[start].max(), rel=0.01)


def test_visitation_is_a_distribution(setup):
    env, q_star = setup
    d = A.compute_visitation(env, A.compute_policy_deterministic(q_star, eps_greedy=0.1))
    assert d.sum() == pytest.approx(1.0) and np.all(d >= 0)


def test_naive_fqi_overestimates_unseen_actions(setup):
    """S24, S40, S42 and C18: with optimal-policy data, Q of actions the data never shows drifts above Q*."""
    env, q_star = setup
    w = A.dataset_weights(env, q_star, "optimal", np.random.default_rng(0))
    torch.manual_seed(0)
    q = A.fitted_q_iteration(env, A.FCNetwork(env), num_itrs=50, weights=w, rng=np.random.default_rng(0))
    rare = w < 1e-4
    assert np.mean((q - q_star)[rare]) > 1.0  # unseen actions: large positive error
    assert abs(np.sum((q - q_star) * w)) < 1.0  # seen actions: small error under the data distribution


def test_cql_is_conservative(setup):
    """S55, S57: CQL-v1 pushes Q below the true values, also under the data distribution."""
    env, q_star = setup
    w = A.dataset_weights(env, q_star, "optimal", np.random.default_rng(0))
    torch.manual_seed(0)
    q = A.conservative_q_iteration(env, A.FCNetwork(env), num_itrs=50, cql_alpha=1.0, weights=w,
                                   rng=np.random.default_rng(0))
    assert np.sum((q - q_star) * w) < 0.0
    assert np.mean(q - q_star) < 0.0


def test_cql_v2_is_less_conservative_than_v1(setup):
    """S55: v1 lower-bounds every Q-value ("can be too conservative"); v2 only the value, "much tighter"."""
    env, q_star = setup
    w = A.dataset_weights(env, q_star, "optimal", np.random.default_rng(0))
    out = {}
    for v in ("v1", "v2"):
        torch.manual_seed(0)
        q = A.conservative_q_iteration(env, A.FCNetwork(env), num_itrs=50, cql_alpha=1.0, weights=w, variant=v,
                                       rng=np.random.default_rng(0))
        out[v] = np.sum((q - q_star) * w)
    assert out["v1"] < out["v2"]


def test_finite_dataset_follows_the_weights(setup):
    env, q_star = setup
    w = A.dataset_weights(env, q_star, "optimal", np.random.default_rng(0))
    data, counts = A.sample_dataset(env, w, 2000, np.random.default_rng(1))
    assert len(data) == 2000 and counts.sum() == 2000
    assert np.corrcoef(counts.reshape(-1), w.reshape(-1))[0, 1] > 0.95
