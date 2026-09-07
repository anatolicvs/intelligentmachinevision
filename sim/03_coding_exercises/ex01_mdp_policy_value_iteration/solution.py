"""
Reference solution: tabular MDP dynamic programming on Cliff Walking.

Mirrors the class/method structure of
`hw4_reinforcement_learning/exercises/ex1_mdp.py` from the ETH Zurich
robot-learning course repo, applied to a self-contained copy of
`hw4_reinforcement_learning/envs/grid_world.py::CliffWalkingEnv`.

Dependencies: Python stdlib, numpy, torch only (torch is imported to satisfy
the "numpy + torch only" constraint of the simulation but is not required by
the algorithms themselves -- tabular DP has no need for autodiff).
"""

from __future__ import annotations

import copy
from typing import List, Tuple

import numpy as np
import torch  # noqa: F401  (imported to satisfy the numpy+torch-only dependency policy)


# --------------------------------------------------------------------------
# Environment: a self-contained numpy copy of CliffWalkingEnv
# (hw4_reinforcement_learning/envs/grid_world.py), including slip_chance.
# --------------------------------------------------------------------------
class CliffWalkingEnv:
    """
    Stochastic Cliff Walking gridworld.

    State:
        state = row * ncol + col

    Actions:
        0: up, 1: down, 2: left, 3: right

    Transition model:
        P[s][a] = [(prob, next_state, reward, done), ...]

    With probability (1 - slip_chance), the intended action is taken.
    With probability slip_chance, the agent slips to one of the other
    actions uniformly at random.
    """

    def __init__(self, ncol: int = 12, nrow: int = 4, slip_chance: float = 0.01):
        self.ncol = ncol
        self.nrow = nrow
        self.slip_chance = slip_chance

        self.n_states = ncol * nrow
        self.n_actions = 4

        self.action_meaning = ["^", "v", "<", ">"]

        self.start_state = (nrow - 1) * ncol
        self.goal_state = nrow * ncol - 1
        self.cliff_states = list(range((nrow - 1) * ncol + 1, nrow * ncol - 1))

        self.P = self._build_transition_model(slip_chance=self.slip_chance)

    def _build_transition_model(self, slip_chance: float = 0.01):
        """Build the transition model P[s][a] = [(prob, next_state, reward, done), ...]."""
        P = [[[] for _ in range(self.n_actions)] for _ in range(self.n_states)]

        # (dx, dy) for [up, down, left, right]
        moves = [
            (0, -1),
            (0, 1),
            (-1, 0),
            (1, 0),
        ]

        for row in range(self.nrow):
            for col in range(self.ncol):
                state = row * self.ncol + col

                for action in range(self.n_actions):
                    # Terminal states (cliff or goal) stay put with 0 reward.
                    if state in self.cliff_states or state == self.goal_state:
                        P[state][action] = [(1.0, state, 0.0, True)]
                        continue

                    for executed_action in range(self.n_actions):
                        dx, dy = moves[executed_action]

                        next_col = min(self.ncol - 1, max(0, col + dx))
                        next_row = min(self.nrow - 1, max(0, row + dy))
                        next_state = next_row * self.ncol + next_col

                        reward = -1.0
                        done = False

                        if next_state in self.cliff_states:
                            reward = -100.0
                            done = True
                        elif next_state == self.goal_state:
                            done = True

                        if executed_action == action:
                            prob = 1 - slip_chance
                        else:
                            prob = slip_chance / (self.n_actions - 1)

                        P[state][action].append((prob, next_state, reward, done))

        return P

    def state_to_pos(self, state: int) -> Tuple[int, int]:
        """Convert state index to (row, col)."""
        row = state // self.ncol
        col = state % self.ncol
        return row, col

    def pos_to_state(self, row: int, col: int) -> int:
        """Convert (row, col) to state index."""
        return row * self.ncol + col


# --------------------------------------------------------------------------
# Shared helper
# --------------------------------------------------------------------------
def _q_value(env: CliffWalkingEnv, v: np.ndarray, s: int, a: int, gamma: float) -> float:
    """Compute the action-value Q(s, a) = sum_{s', r} P(s', r | s, a) [r + gamma * v(s')]."""
    q = 0.0
    for prob, next_state, reward, done in env.P[s][a]:
        bootstrap = 0.0 if done else v[next_state]
        q += prob * (reward + gamma * bootstrap)
    return q


class PolicyIteration:
    """
    Policy iteration for a finite tabular MDP.

    Attributes:
        env:
            Environment object. We assume:
                - env.n_states: int
                - env.n_actions: int
                - env.P[s][a] = [(prob, next_state, reward, done)]
        theta: float
            Convergence threshold for policy evaluation.
        gamma: float
            Discount factor.
        v: np.ndarray, shape (n_states,)
            State-value function.
        pi: np.ndarray, shape (n_states, n_actions)
            Stochastic policy. Each row pi[s] is a probability distribution
            over actions at state s.
    """

    def __init__(self, env: CliffWalkingEnv, theta: float = 1e-3, gamma: float = 0.9):
        """Initialize policy iteration."""
        self.env = env
        self.theta = theta
        self.gamma = gamma

        self.v = np.zeros(self.env.n_states, dtype=float)

        self.pi = np.ones((self.env.n_states, self.env.n_actions), dtype=float)
        self.pi /= self.env.n_actions

    def policy_evaluation(self) -> np.ndarray:
        """
        Evaluate the current policy until convergence.

        Input:
            Uses:
                - self.pi: np.ndarray, shape (n_states, n_actions)
                - self.v:  np.ndarray, shape (n_states,)
                - self.env.P

        Output:
            Updates and returns:
                - self.v: np.ndarray, shape (n_states,)
        """
        while True:
            max_diff = 0.0
            new_v = np.zeros_like(self.v)

            for s in range(self.env.n_states):
                qsa_list = []
                for a in range(self.env.n_actions):
                    qsa = self.pi[s][a] * _q_value(self.env, self.v, s, a, self.gamma)
                    qsa_list.append(qsa)

                new_v[s] = sum(qsa_list)
                max_diff = max(max_diff, abs(new_v[s] - self.v[s]))

            self.v = new_v

            if max_diff < self.theta:
                break

        return self.v

    def policy_improvement(self) -> np.ndarray:
        """
        Improve the current policy greedily with respect to the current value function.

        Input:
            Uses:
                - self.v: np.ndarray, shape (n_states,)
                - self.env.P

        Output:
            Updates and returns:
                - self.pi: np.ndarray, shape (n_states, n_actions)

        We assign equal probability to all greedy actions (ties are allowed).
        """
        for s in range(self.env.n_states):
            qsa_list = []
            for a in range(self.env.n_actions):
                qsa = _q_value(self.env, self.v, s, a, self.gamma)
                qsa_list.append(qsa)

            max_q = max(qsa_list)
            num_best_actions = sum(np.isclose(qsa_list, max_q))
            self.pi[s] = [
                1.0 / num_best_actions if np.isclose(q, max_q) else 0.0
                for q in qsa_list
            ]

        return self.pi

    def policy_iteration(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run policy iteration until the policy no longer changes.

        Input:
            Uses:
                - env.P
                - self.theta
                - self.gamma

        Output:
            v:  np.ndarray, shape (n_states,)
                Final converged value function.
            pi: np.ndarray, shape (n_states, n_actions)
                Final improved policy.

        Main loop:
            1. Policy evaluation
            2. Policy improvement
            3. Stop when the policy is unchanged
        """
        while True:
            old_pi = copy.deepcopy(self.pi)

            self.policy_evaluation()
            new_pi = self.policy_improvement()

            if np.allclose(old_pi, new_pi):
                break

        return self.v, self.pi


class ValueIteration:
    """
    Value iteration for a finite tabular MDP.

    Attributes:
        env:
            Environment object with tabular transition model env.P.
        theta: float
            Convergence threshold.
        gamma: float
            Discount factor.
        v: np.ndarray, shape (n_states,)
            State-value function.
        pi: np.ndarray, shape (n_states, n_actions)
            Greedy policy extracted from the converged value function.
    """

    def __init__(self, env: CliffWalkingEnv, theta: float = 1e-3, gamma: float = 0.9):
        """Initialize value iteration."""
        self.env = env
        self.theta = theta
        self.gamma = gamma

        self.v = np.zeros(self.env.n_states, dtype=float)
        self.pi = np.zeros((self.env.n_states, self.env.n_actions), dtype=float)

    def value_iteration(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run value iteration until convergence.

        Input:
            Uses:
                - self.v: np.ndarray, shape (n_states,)
                - self.env.P

        Output:
            Returns:
                - v:  np.ndarray, shape (n_states,)
                - pi: np.ndarray, shape (n_states, n_actions)
        """
        while True:
            max_diff = 0.0
            new_v = np.zeros_like(self.v)

            for s in range(self.env.n_states):
                qsa_list = []
                for a in range(self.env.n_actions):
                    qsa = _q_value(self.env, self.v, s, a, self.gamma)
                    qsa_list.append(qsa)

                new_v[s] = max(qsa_list)
                max_diff = max(max_diff, abs(new_v[s] - self.v[s]))

            self.v = new_v

            if max_diff < self.theta:
                break

        self.get_policy()
        return self.v, self.pi

    def get_policy(self) -> np.ndarray:
        """
        Extract a greedy policy from the converged value function.

        Input:
            Uses:
                - self.v: np.ndarray, shape (n_states,)

        Output:
            Updates and returns:
                - self.pi: np.ndarray, shape (n_states, n_actions)
        """
        for s in range(self.env.n_states):
            qsa_list = []
            for a in range(self.env.n_actions):
                qsa = _q_value(self.env, self.v, s, a, self.gamma)
                qsa_list.append(qsa)

            max_q = max(qsa_list)
            num_best_actions = sum(np.isclose(qsa_list, max_q))
            self.pi[s] = [
                1.0 / num_best_actions if np.isclose(q, max_q) else 0.0
                for q in qsa_list
            ]

        return self.pi


# --------------------------------------------------------------------------
# Utility for tests / README examples: roll out a greedy path from start.
# --------------------------------------------------------------------------
def greedy_path(env: CliffWalkingEnv, pi: np.ndarray, max_steps: int = 200) -> List[int]:
    """
    Roll out the most-likely action of `pi` from env.start_state until the
    goal is reached, a cliff state is entered, or max_steps is exceeded.

    Ties in pi[s] are broken by taking the first max-probability action
    (deterministic, since np.argmax returns the first maximizer).
    """
    state = env.start_state
    path = [state]
    for _ in range(max_steps):
        if state == env.goal_state or state in env.cliff_states:
            break
        action = int(np.argmax(pi[state]))
        # Deterministic rollout: follow the intended action (no slipping),
        # i.e. take the outcome in env.P[state][action] whose executed
        # action matches the intended one (highest-probability outcome).
        outcomes = env.P[state][action]
        prob, next_state, _reward, _done = max(outcomes, key=lambda o: o[0])
        state = next_state
        path.append(state)
    return path
