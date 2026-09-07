"""Tests for ex06_dagger_loop.

Runs against `solution` by default; set SIM_IMPL=exercise to test your own
attempt in `exercise.py` instead.

    cd sim/03_coding_exercises/ex06_dagger_loop
    python test_exercise.py                 # tests solution.py
    SIM_IMPL=exercise python test_exercise.py  # tests exercise.py

Also runnable under pytest: `pytest test_exercise.py`.

All artifacts (BC dataset/policy, DAgger run, HG-DAgger run) are computed ONCE and
cached at module scope so the many assertions below share a single ~15s training
run instead of retraining repeatedly.
"""
from __future__ import annotations

import functools
import importlib
import os
import sys
import traceback

import numpy as np

IMPL_NAME = "exercise" if os.environ.get("SIM_IMPL") == "exercise" else "solution"
impl = importlib.import_module(IMPL_NAME)

# Hyperparameters shared by every test (kept modest so the whole suite runs fast).
N_EXPERT_EPISODES = 100
BC_EPOCHS = 500
N_EVAL_EPISODES = 200
N_DAGGER_ITERS = 3
DAGGER_EPISODES_PER_ITER = 15
DAGGER_EPOCHS_PER_ITER = 300
HG_THRESHOLD = 0.03


# --------------------------------------------------------------------------------
# Cached fixtures (plain functions + functools.lru_cache, so this works whether
# tests are collected by pytest or run by the __main__ block below).
# --------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _bc_artifacts():
    train_env = impl.ObstacleNavEnv(mode="train")
    adv_env = impl.ObstacleNavEnv(mode="adversarial")
    states0, actions0 = impl.collect_expert_dataset(
        train_env, impl.expert_action, n_episodes=N_EXPERT_EPISODES, seed=1000
    )
    bc_policy = impl.train_bc(states0, actions0, epochs=BC_EPOCHS, seed=0)
    bc_fn = impl.policy_action_fn(bc_policy)
    return {
        "train_env": train_env,
        "adv_env": adv_env,
        "states0": states0,
        "actions0": actions0,
        "bc_policy": bc_policy,
        "bc_fn": bc_fn,
    }


@functools.lru_cache(maxsize=1)
def _dagger_artifacts():
    bc = _bc_artifacts()
    betas = impl.linear_beta_schedule(N_DAGGER_ITERS)
    # Fresh policy object with the BC weights, so the cached bc_policy is untouched.
    policy = impl.BCPolicy()
    policy.load_state_dict(bc["bc_policy"].state_dict())
    final_policy, states, actions, history = impl.dagger(
        bc["adv_env"],
        impl.expert_action,
        policy,
        N_DAGGER_ITERS,
        betas,
        bc["states0"],
        bc["actions0"],
        n_episodes_per_iter=DAGGER_EPISODES_PER_ITER,
        epochs_per_iter=DAGGER_EPOCHS_PER_ITER,
        seed=42,
    )
    return {
        "betas": betas,
        "policy": final_policy,
        "fn": impl.policy_action_fn(final_policy),
        "states": states,
        "actions": actions,
        "history": history,
    }


@functools.lru_cache(maxsize=1)
def _hg_dagger_artifacts():
    bc = _bc_artifacts()
    policy = impl.BCPolicy()
    policy.load_state_dict(bc["bc_policy"].state_dict())
    final_policy, states, actions, history = impl.hg_dagger(
        bc["adv_env"],
        impl.expert_action,
        policy,
        N_DAGGER_ITERS,
        HG_THRESHOLD,
        init_states=bc["states0"],
        init_actions=bc["actions0"],
        n_episodes_per_iter=DAGGER_EPISODES_PER_ITER,
        epochs_per_iter=DAGGER_EPOCHS_PER_ITER,
        seed=123,
    )
    return {
        "policy": final_policy,
        "fn": impl.policy_action_fn(final_policy),
        "states": states,
        "actions": actions,
        "history": history,
    }


# --------------------------------------------------------------------------------
# Environment / expert
# --------------------------------------------------------------------------------
def test_env_reset_and_step_shapes():
    env = impl.ObstacleNavEnv(mode="train")
    state = env.reset(seed=0)
    assert state.shape == (4,)
    assert state.dtype == np.float32
    next_state, done, info = env.step(np.array([0.01, 0.01]))
    assert next_state.shape == (4,)
    assert isinstance(done, bool)
    assert set(info.keys()) >= {"success", "collision", "timeout"}


def test_env_train_vs_adversarial_obstacle_distributions_differ():
    train_env = impl.ObstacleNavEnv(mode="train")
    adv_env = impl.ObstacleNavEnv(mode="adversarial")
    train_obstacles = np.array([train_env.reset(seed=i)[2:4] for i in range(200)])
    adv_obstacles = np.array([adv_env.reset(seed=i)[2:4] for i in range(200)])
    # Adversarial obstacle x should be far more spread out (it's shifted +-0.28
    # from the training center most of the time) than the training distribution.
    assert adv_obstacles[:, 0].std() > 3 * train_obstacles[:, 0].std()


def test_expert_is_a_reliable_oracle_on_both_distributions():
    train_env = impl.ObstacleNavEnv(mode="train")
    adv_env = impl.ObstacleNavEnv(mode="adversarial")
    train_sr = impl.evaluate_success_rate(train_env, impl.expert_action, n_episodes=100, seed0=0)
    adv_sr = impl.evaluate_success_rate(adv_env, impl.expert_action, n_episodes=100, seed0=0)
    assert train_sr >= 0.95, f"expert should reliably solve the training distribution, got {train_sr}"
    assert adv_sr >= 0.95, f"expert should reliably solve the adversarial distribution too, got {adv_sr}"


def test_expert_can_label_an_arbitrary_state():
    # The oracle must work on ANY (agent, obstacle) pair, not just states along
    # its own rollout -- this is what DAgger's relabelling step depends on.
    state = np.array([0.9, 0.1, 0.5, 0.35], dtype=np.float32)
    action = impl.expert_action(state)
    assert action.shape == (2,)
    assert np.linalg.norm(action) <= impl.MAX_SPEED + 1e-6


# --------------------------------------------------------------------------------
# Behaviour cloning
# --------------------------------------------------------------------------------
def test_bc_success_in_distribution_above_0_8():
    bc = _bc_artifacts()
    sr = impl.evaluate_success_rate(bc["train_env"], bc["bc_fn"], n_episodes=N_EVAL_EPISODES, seed0=5000)
    assert sr > 0.8, f"BC in-distribution success rate too low: {sr}"


def test_bc_degrades_on_adversarial_distribution():
    bc = _bc_artifacts()
    train_sr = impl.evaluate_success_rate(bc["train_env"], bc["bc_fn"], n_episodes=N_EVAL_EPISODES, seed0=5000)
    adv_sr = impl.evaluate_success_rate(bc["adv_env"], bc["bc_fn"], n_episodes=N_EVAL_EPISODES, seed0=5000)
    assert adv_sr < train_sr, "BC should generalize worse under the adversarial obstacle shift (covariate shift)"


# --------------------------------------------------------------------------------
# Beta schedule
# --------------------------------------------------------------------------------
def test_beta_schedule_goes_from_1_to_0():
    betas = impl.linear_beta_schedule(5)
    assert betas.shape == (5,)
    assert betas[0] == 1.0
    assert betas[-1] == 0.0
    assert np.all(np.diff(betas) <= 0), "beta schedule should be non-increasing"


def test_beta_schedule_single_iteration():
    betas = impl.linear_beta_schedule(1)
    assert betas.shape == (1,)
    assert betas[0] == 1.0


# --------------------------------------------------------------------------------
# DAgger
# --------------------------------------------------------------------------------
def test_dagger_beats_bc_on_adversarial_distribution():
    bc = _bc_artifacts()
    dg = _dagger_artifacts()
    bc_adv_sr = impl.evaluate_success_rate(bc["adv_env"], bc["bc_fn"], n_episodes=N_EVAL_EPISODES, seed0=5000)
    dagger_adv_sr = impl.evaluate_success_rate(bc["adv_env"], dg["fn"], n_episodes=N_EVAL_EPISODES, seed0=5000)
    assert dagger_adv_sr > bc_adv_sr, (
        f"DAgger should improve adversarial success over plain BC after "
        f"{N_DAGGER_ITERS} iterations: BC={bc_adv_sr}, DAgger={dagger_adv_sr}"
    )


def test_dagger_dataset_grows_by_visited_states():
    bc = _bc_artifacts()
    dg = _dagger_artifacts()
    history = dg["history"]
    # dataset only ever grows, one entry per iteration
    assert len(history.dataset_size) == N_DAGGER_ITERS
    assert all(b >= a for a, b in zip(history.dataset_size, history.dataset_size[1:]))
    # total growth = states actually appended, and matches the returned arrays
    assert dg["states"].shape[0] == history.dataset_size[-1]
    assert dg["states"].shape[0] > bc["states0"].shape[0]
    assert dg["actions"].shape == (dg["states"].shape[0], 2)
    # first iteration alone must have added at least one visited state per episode
    first_iter_growth = history.dataset_size[0] - bc["states0"].shape[0]
    assert first_iter_growth >= DAGGER_EPISODES_PER_ITER


def test_dagger_beta_history_matches_schedule():
    dg = _dagger_artifacts()
    np.testing.assert_allclose(dg["history"].beta, dg["betas"])


def test_covariate_shift_decreases_after_dagger():
    bc = _bc_artifacts()
    dg = _dagger_artifacts()

    def visited_states(env, fn, n_episodes=30, seed0=9000):
        rows = []
        for i in range(n_episodes):
            _ok, states = impl.rollout_episode(env, fn, seed0 + i)
            rows.append(states)
        return np.concatenate(rows, axis=0)

    bc_visited = visited_states(bc["adv_env"], bc["bc_fn"])
    dagger_visited = visited_states(bc["adv_env"], dg["fn"])

    shift_before = impl.covariate_shift(bc["states0"], bc_visited)
    shift_after = impl.covariate_shift(dg["states"], dagger_visited)

    assert shift_after < shift_before, (
        f"covariate shift (mean NN distance of adversarial rollout states to the "
        f"training set) should drop after DAgger: before={shift_before}, after={shift_after}"
    )


def test_covariate_shift_metric_basic_properties():
    ref = np.zeros((5, 2), dtype=np.float32)
    query = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    # nearest neighbour of (3,4) to the origin is 5; of (0,0) is 0 -> mean 2.5
    assert abs(impl.covariate_shift(ref, query) - 2.5) < 1e-5
    assert impl.covariate_shift(ref, ref) < 1e-5


# --------------------------------------------------------------------------------
# HG-DAgger
# --------------------------------------------------------------------------------
def test_hg_dagger_improves_over_bc_with_gated_relabeling():
    bc = _bc_artifacts()
    hg = _hg_dagger_artifacts()
    bc_adv_sr = impl.evaluate_success_rate(bc["adv_env"], bc["bc_fn"], n_episodes=N_EVAL_EPISODES, seed0=5000)
    hg_adv_sr = impl.evaluate_success_rate(bc["adv_env"], hg["fn"], n_episodes=N_EVAL_EPISODES, seed0=5000)
    assert hg_adv_sr > bc_adv_sr, f"HG-DAgger should also improve over BC: BC={bc_adv_sr}, HG-DAgger={hg_adv_sr}"


def test_hg_dagger_only_logs_intervention_steps():
    bc = _bc_artifacts()
    dg = _dagger_artifacts()
    hg = _hg_dagger_artifacts()
    history = hg["history"]
    assert len(history.dataset_size) == N_DAGGER_ITERS
    assert len(history.n_interventions) == N_DAGGER_ITERS
    assert all(n >= 0 for n in history.n_interventions)
    total_growth = hg["states"].shape[0] - bc["states0"].shape[0]
    assert total_growth == sum(history.n_interventions), (
        "HG-DAgger dataset growth must equal the number of logged interventions "
        "(gated relabeling), not the number of states visited"
    )
    # Gated relabeling should add far fewer rows than vanilla DAgger's log-everything
    # aggregation over the same number of iterations/episodes.
    dagger_growth = dg["states"].shape[0] - bc["states0"].shape[0]
    assert total_growth < dagger_growth


if __name__ == "__main__":
    test_fns = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    n_pass = 0
    n_fail = 0
    for name, fn in test_fns:
        try:
            fn()
        except Exception:
            n_fail += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            n_pass += 1
            print(f"PASS {name}")
    print(f"\n{n_pass} passed, {n_fail} failed (impl={IMPL_NAME})")
    sys.exit(0 if n_fail == 0 else 1)
