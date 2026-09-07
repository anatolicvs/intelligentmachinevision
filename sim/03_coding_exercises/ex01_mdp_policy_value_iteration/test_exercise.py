"""
Tests for ex01_mdp_policy_value_iteration.

Runnable two ways:
    python test_exercise.py                  # discovers and runs all test_*
    pytest test_exercise.py

By default this imports the reference implementation from `solution.py`.
Set SIM_IMPL=exercise to instead test the candidate-facing stub in
`exercise.py` (expected to fail with NotImplementedError until filled in).
"""

from __future__ import annotations

import importlib
import os
import sys
import traceback

import numpy as np

_IMPL_NAME = "exercise" if os.environ.get("SIM_IMPL") == "exercise" else "solution"
_impl = importlib.import_module(_IMPL_NAME)

CliffWalkingEnv = _impl.CliffWalkingEnv
PolicyIteration = _impl.PolicyIteration
ValueIteration = _impl.ValueIteration
greedy_path = _impl.greedy_path


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _row_of_states(env: CliffWalkingEnv, states, row: int) -> int:
    """Count how many of `states` lie in grid row `row`."""
    return sum(1 for s in states if env.state_to_pos(s)[0] == row)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def test_policy_evaluation_matches_bellman_expectation():
    """For a fixed uniform-random policy, policy_evaluation must satisfy the
    Bellman expectation equation to within a small residual."""
    env = CliffWalkingEnv(ncol=6, nrow=3, slip_chance=0.1)
    agent = PolicyIteration(env, theta=1e-6, gamma=0.9)
    v = agent.policy_evaluation()

    # Check the Bellman expectation equation holds for a handful of states.
    for s in [0, 1, env.n_states - 1 - env.ncol]:
        expected = 0.0
        for a in range(env.n_actions):
            qsa = 0.0
            for prob, next_state, reward, done in env.P[s][a]:
                bootstrap = 0.0 if done else v[next_state]
                qsa += prob * (reward + agent.gamma * bootstrap)
            expected += agent.pi[s][a] * qsa
        assert abs(expected - v[s]) < 1e-3, f"state {s}: {expected} vs {v[s]}"


def test_policy_improvement_is_greedy_and_normalized():
    """After policy_improvement, each row of pi must be a valid probability
    distribution concentrated on the maximizing action(s) of Q(s, .)."""
    env = CliffWalkingEnv(ncol=6, nrow=3, slip_chance=0.05)
    agent = PolicyIteration(env, theta=1e-6, gamma=0.95)
    agent.policy_evaluation()
    pi = agent.policy_improvement()

    assert pi.shape == (env.n_states, env.n_actions)
    row_sums = pi.sum(axis=1)
    assert np.allclose(row_sums, 1.0), "each policy row must sum to 1"
    assert np.all(pi >= -1e-9), "policy probabilities must be non-negative"

    # Non-terminal states should not put mass on a strictly suboptimal action.
    s = env.start_state
    qsa_list = []
    for a in range(env.n_actions):
        qsa = 0.0
        for prob, next_state, reward, done in env.P[s][a]:
            bootstrap = 0.0 if done else agent.v[next_state]
            qsa += prob * (reward + agent.gamma * bootstrap)
        qsa_list.append(qsa)
    max_q = max(qsa_list)
    for a in range(env.n_actions):
        if pi[s][a] > 0:
            assert abs(qsa_list[a] - max_q) < 1e-6


def test_policy_iteration_and_value_iteration_agree():
    """PI and VI must converge to the same optimal value function and to
    policies that are greedy w.r.t. that value function (they need not be
    bit-identical stochastic policies under ties, but their values must
    match and neither should be improvable over the other)."""
    env = CliffWalkingEnv(ncol=12, nrow=4, slip_chance=0.05)

    pi_agent = PolicyIteration(env, theta=1e-6, gamma=0.95)
    v_pi, pi_pi = pi_agent.policy_iteration()

    vi_agent = ValueIteration(env, theta=1e-6, gamma=0.95)
    v_vi, pi_vi = vi_agent.value_iteration()

    assert np.allclose(v_pi, v_vi, atol=1e-2), "PI and VI value functions must agree"

    # Greedy actions (argmax over pi row) should match at (almost) every
    # non-terminal state; ties under near-equal Q-values are tolerated.
    mismatches = 0
    for s in range(env.n_states):
        if s in env.cliff_states or s == env.goal_state:
            continue
        a_pi = int(np.argmax(pi_pi[s]))
        a_vi = int(np.argmax(pi_vi[s]))
        if a_pi != a_vi:
            mismatches += 1
    assert mismatches <= 2, f"too many greedy-action mismatches between PI and VI: {mismatches}"


def test_greedy_path_avoids_the_cliff():
    """The greedy policy from either method must reach the goal without ever
    stepping into a cliff state."""
    env = CliffWalkingEnv(ncol=12, nrow=4, slip_chance=0.05)
    vi_agent = ValueIteration(env, theta=1e-6, gamma=0.95)
    _v, pi = vi_agent.value_iteration()

    path = greedy_path(env, pi)
    assert path[-1] == env.goal_state, f"greedy path did not reach the goal: {path}"
    assert all(s not in env.cliff_states for s in path), f"greedy path touched the cliff: {path}"


def test_value_at_start_is_negative_and_increases_as_slip_chance_decreases():
    """Every step costs at least -1, so V(start) < 0 for any reasonable
    gamma. And since a slip is only ever harmful (it can turn a safe step
    into a cliff fall) or neutral, less slip should never hurt: V(start)
    with a low slip_chance must be >= V(start) with a high slip_chance."""
    env_hi = CliffWalkingEnv(ncol=12, nrow=4, slip_chance=0.3)
    env_lo = CliffWalkingEnv(ncol=12, nrow=4, slip_chance=0.01)

    agent_hi = ValueIteration(env_hi, theta=1e-6, gamma=0.95)
    v_hi, _ = agent_hi.value_iteration()

    agent_lo = ValueIteration(env_lo, theta=1e-6, gamma=0.95)
    v_lo, _ = agent_lo.value_iteration()

    assert v_hi[env_hi.start_state] < 0.0
    assert v_lo[env_lo.start_state] < 0.0
    assert v_lo[env_lo.start_state] >= v_hi[env_hi.start_state] - 1e-6, (
        f"lower slip_chance should give value >= higher slip_chance: "
        f"{v_lo[env_lo.start_state]} vs {v_hi[env_hi.start_state]}"
    )


def test_higher_slip_chance_moves_greedy_path_away_from_cliff():
    """With a high slip_chance, the optimal policy should route the greedy
    path further from the cliff (row nrow-1) than with a low slip_chance,
    since a slip near the cliff risks a -100 fall while a slip further away
    is comparatively harmless. We use the average grid row of the greedy
    path as a distance-from-cliff proxy (row 0 = top = farthest from the
    cliff at row nrow-1): the high-slip path's average row must be
    strictly smaller (i.e. it stays further from the cliff) than the
    low-slip path's."""
    env_lo = CliffWalkingEnv(ncol=12, nrow=4, slip_chance=0.01)
    env_hi = CliffWalkingEnv(ncol=12, nrow=4, slip_chance=0.3)

    agent_lo = ValueIteration(env_lo, theta=1e-6, gamma=0.95)
    _, pi_lo = agent_lo.value_iteration()
    path_lo = greedy_path(env_lo, pi_lo)

    agent_hi = ValueIteration(env_hi, theta=1e-6, gamma=0.95)
    _, pi_hi = agent_hi.value_iteration()
    path_hi = greedy_path(env_hi, pi_hi)

    avg_row_lo = np.mean([env_lo.state_to_pos(s)[0] for s in path_lo])
    avg_row_hi = np.mean([env_hi.state_to_pos(s)[0] for s in path_hi])

    assert avg_row_hi < avg_row_lo, (
        f"higher slip_chance should move the greedy path further from the "
        f"cliff (smaller average row): avg_row_lo={avg_row_lo} (path={path_lo}), "
        f"avg_row_hi={avg_row_hi} (path={path_hi})"
    )

    # Sanity: at least count-based check too -- the high-slip path should
    # not spend MORE states in the row directly on the cliff edge than the
    # low-slip path.
    cliff_row = env_lo.nrow - 1
    edge_row = cliff_row - 1
    lo_edge = _row_of_states(env_lo, path_lo, edge_row)
    hi_edge = _row_of_states(env_hi, path_hi, edge_row)
    assert hi_edge <= lo_edge, (
        f"higher slip_chance should not increase time spent hugging the cliff edge: "
        f"lo_edge={lo_edge}, hi_edge={hi_edge}"
    )


def test_gamma_near_zero_is_myopic_gamma_near_one_is_farsighted():
    """With gamma close to 0, the agent barely looks beyond the immediate
    step reward, so |V(start)| should be small (close to a single-step
    cost). With gamma close to 1, the agent must account for the full
    multi-step cost to the goal, so |V(start)| should be much larger in
    magnitude."""
    env = CliffWalkingEnv(ncol=12, nrow=4, slip_chance=0.05)

    agent_low_gamma = ValueIteration(env, theta=1e-6, gamma=0.01)
    v_low_gamma, _ = agent_low_gamma.value_iteration()

    agent_high_gamma = ValueIteration(env, theta=1e-6, gamma=0.99)
    v_high_gamma, _ = agent_high_gamma.value_iteration()

    start = env.start_state
    assert abs(v_low_gamma[start]) < abs(v_high_gamma[start]), (
        f"|V(start)| should grow with gamma: gamma=0.01 -> {v_low_gamma[start]}, "
        f"gamma=0.99 -> {v_high_gamma[start]}"
    )
    # With gamma near 0, the agent essentially only sees the immediate
    # reward of the first step (~-1), so the magnitude should be small.
    assert abs(v_low_gamma[start]) < 5.0


def test_transition_probabilities_are_well_formed():
    """Sanity-check the given CliffWalkingEnv transition model itself:
    outcome probabilities for each (s, a) must sum to 1."""
    env = CliffWalkingEnv(ncol=5, nrow=3, slip_chance=0.2)
    for s in range(env.n_states):
        for a in range(env.n_actions):
            total_prob = sum(o[0] for o in env.P[s][a])
            assert abs(total_prob - 1.0) < 1e-9, f"P[{s}][{a}] does not sum to 1: {total_prob}"


# --------------------------------------------------------------------------
# __main__ runner: discover and run every test_* function.
# --------------------------------------------------------------------------
def _run_all():
    module = sys.modules[__name__]
    test_names = sorted(
        name for name in dir(module) if name.startswith("test_") and callable(getattr(module, name))
    )

    print(f"Running {len(test_names)} tests against implementation: '{_IMPL_NAME}'\n")

    n_passed = 0
    n_failed = 0
    for name in test_names:
        test_fn = getattr(module, name)
        try:
            test_fn()
        except Exception as exc:  # noqa: BLE001
            n_failed += 1
            print(f"FAIL: {name}")
            print(f"      {type(exc).__name__}: {exc}")
            if os.environ.get("SIM_VERBOSE"):
                traceback.print_exc()
        else:
            n_passed += 1
            print(f"PASS: {name}")

    print(f"\n{n_passed} passed, {n_failed} failed out of {len(test_names)} tests.")
    return n_failed == 0


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
