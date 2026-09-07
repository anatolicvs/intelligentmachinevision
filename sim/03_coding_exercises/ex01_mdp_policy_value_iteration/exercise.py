"""
Interview coding exercise: tabular MDP dynamic programming (policy iteration
and value iteration) on a stochastic Cliff Walking gridworld.

WHAT THE INTERVIEWER SAYS
--------------------------
"Here's a small MDP: a 4x12 Cliff Walking grid. The agent starts at the
bottom-left, the goal is at the bottom-right, and the bottom row between them
is a cliff -- stepping into it costs -100 and ends the episode. Every other
step costs -1. The environment is stochastic: with probability
`slip_chance` the agent's action is replaced by a uniformly random other
action. You're given the full transition model `env.P[s][a] = [(prob,
next_state, reward, done), ...]`. Implement policy iteration and value
iteration to find the optimal value function and policy. Then extract a
greedy policy and tell me what you'd expect the optimal path to look like as
the environment gets more stochastic."

TIME BUDGET: 15-25 minutes for policy_evaluation + policy_improvement +
policy_iteration + value_iteration + get_policy. A strong candidate finishes
the core DP loop in under 15 minutes and spends the rest reasoning about the
slip_chance effect on the optimal policy (hugging the cliff vs. staying
safely away from it) and about PI vs. VI convergence trade-offs.

WHAT A STRONG SOLUTION SHOWS
-----------------------------
- Correctly applies the Bellman expectation equation (policy evaluation) and
  the Bellman optimality equation (value/policy improvement), summing over
  ALL stochastic outcomes of an action, not just the intended one.
- Understands that `done=True` outcomes must NOT bootstrap through `gamma *
  v[next_state]` (terminal states have zero continuation value).
- Gets the convergence check right (max abs value-function change < theta),
  and the stopping condition for policy iteration (policy is unchanged, not
  just the value function).
- Can articulate, without being told, that a stochastic transition model
  ("slip") makes the optimal policy more conservative -- it moves away from
  high-cost regions (the cliff) because a slip near the cliff is
  catastrophic (-100), even though the deterministic-optimal path would hug
  the cliff to minimize step count.
- Connects this DP toy problem to how they would think about a *learned*
  policy under model uncertainty or domain randomization in a real
  robotics data pipeline.

Mirrors the class/method structure of
`hw4_reinforcement_learning/exercises/ex1_mdp.py` from the ETH Zurich
robot-learning course repo, applied to a self-contained copy of
`hw4_reinforcement_learning/envs/grid_world.py::CliffWalkingEnv`.

Dependencies allowed: Python stdlib, numpy, torch only.
"""

from __future__ import annotations

import copy
from typing import List, Tuple

import numpy as np
import torch  # noqa: F401  (dependency policy: numpy + torch only, torch unused here)


# --------------------------------------------------------------------------
# Environment: a self-contained numpy copy of CliffWalkingEnv
# (hw4_reinforcement_learning/envs/grid_world.py), including slip_chance.
# This part is given -- you do not need to modify it.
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

        # Initialize value function to zeros.
        self.v = np.zeros(self.env.n_states, dtype=float)

        # Initialize policy to uniform random.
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

        Iteratively apply the Bellman *expectation* equation for the current
        policy pi, in place over a full sweep of all states, until the
        maximum change in v is below self.theta:

            v_pi(s) = sum_a pi(s, a) * sum_{s', r} P(s', r | s, a) [r + gamma * v_pi(s')]

        where the inner sum over (s', r) is exactly the list of
        (prob, next_state, reward, done) tuples in env.P[s][a], and a done=True
        outcome contributes 0 continuation value (no bootstrapping past a
        terminal state).
        """
        # Hint 1: You need TWO nested loops inside the sweep: for each state s,
        #   loop over actions a; for each action, loop over the outcomes in
        #   env.P[s][a] to compute the action-value Q(s, a).
        # Hint 2: Q(s, a) = sum over (prob, next_state, reward, done) in env.P[s][a]
        #   of prob * (reward + gamma * v[next_state]), but use 0 instead of
        #   v[next_state] whenever done is True.
        # Hint 3: v_pi(s) is the pi[s]-weighted sum of the per-action Q(s, a)
        #   values you just computed; track the largest |new_v[s] - v[s]| across
        #   all states in this sweep and stop the while loop once it drops
        #   below self.theta.
        while True:
            max_diff = 0.0
            new_v = np.zeros_like(self.v)

            for s in range(self.env.n_states):
                qsa_list = []
                for a in range(self.env.n_actions):
                    qsa = 0.0

                    # TODO: compute the updated value of state s under the current policy.
                    #
                    # Suggested steps:
                    # 1. For each action a, compute the action-value q_pi(s, a) under self.v
                    # 2. Weight q_pi(s, a) by pi[s][a]
                    # 3. Sum over all actions to obtain new_v[s]
                    raise NotImplementedError("TODO")

                new_v[s] = sum(qsa_list)
                max_diff = max(max_diff, abs(new_v[s] - self.v[s]))

            self.v = new_v

            # TODO: stop the while loop when the value function has converged
            # (max_diff < self.theta), otherwise continue sweeping.
            raise NotImplementedError("TODO")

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
        # Hint 1: For every state s, compute Q(s, a) for all actions a using
        #   the SAME formula as in policy_evaluation, but now over the
        #   CURRENT self.v (which no longer needs to correspond to any
        #   particular policy).
        # Hint 2: The greedy policy puts all its probability mass on the
        #   action(s) that maximize Q(s, a); the tie-breaking code below
        #   (np.isclose against max_q) is already provided.
        # Hint 3: This is almost a copy-paste of the inner double loop from
        #   policy_evaluation, minus the pi[s][a] weighting -- factor the
        #   Q(s, a) computation out mentally (or into a helper) once you
        #   notice the duplication.
        for s in range(self.env.n_states):
            qsa_list = []
            for a in range(self.env.n_actions):
                qsa = 0.0

                # TODO: compute qsa_list for all actions at state s
                raise NotImplementedError("TODO")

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
        # Hint 1: This method should be short -- it just alternates calling
        #   self.policy_evaluation() and self.policy_improvement() and checks
        #   whether the policy changed.
        # Hint 2: self.policy_improvement() both updates self.pi in place AND
        #   returns it -- capture the return value as `new_pi` to compare
        #   against `old_pi`.
        # Hint 3: Compare `old_pi` and `new_pi` with np.allclose (already
        #   wired below) to decide whether to break.
        while True:
            old_pi = copy.deepcopy(self.pi)

            # TODO: implement the main loop of policy iteration:
            # 1. Run policy evaluation to update self.v for the current self.pi
            # 2. Run policy improvement to update self.pi and capture it as new_pi
            raise NotImplementedError("TODO")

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

        Iteratively apply the Bellman *optimality* equation, in place over a
        full sweep of all states, until the maximum change in v is below
        self.theta:

            v*(s) = max_a sum_{s', r} P(s', r | s, a) [r + gamma * v*(s')]

        Unlike policy_evaluation, there is no policy weighting here -- take
        the MAX over actions instead of a pi-weighted sum.
        """
        # Hint 1: The structure is almost identical to policy_evaluation's
        #   inner double loop -- compute Q(s, a) for every action the same
        #   way (sum over env.P[s][a] outcomes, no bootstrap through done
        #   states).
        # Hint 2: The key difference from policy evaluation: new_v[s] is
        #   max(qsa_list), not a pi-weighted sum -- there is no policy here,
        #   you are directly computing the optimal value function.
        # Hint 3: After the while loop converges (same max_diff < self.theta
        #   check as policy_evaluation), call self.get_policy() to extract
        #   the greedy policy before returning.
        while True:
            max_diff = 0.0
            new_v = np.zeros_like(self.v)

            for s in range(self.env.n_states):
                qsa_list = []
                for a in range(self.env.n_actions):
                    qsa = 0.0

                    # TODO: compute all action-values Q(s, a)
                    raise NotImplementedError("TODO")

                new_v[s] = max(qsa_list)
                max_diff = max(max_diff, abs(new_v[s] - self.v[s]))

            self.v = new_v

            # TODO: stop the while loop when the value function has converged
            raise NotImplementedError("TODO")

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
        # Hint 1: This is exactly the Q(s, a) computation you already wrote
        #   twice above (policy_evaluation, value_iteration) -- same formula,
        #   just no policy weighting and no max, only the raw Q(s, a) list
        #   that the tie-breaking code below then converts into a policy.
        # Hint 2: Do not forget the done=True -> no bootstrap rule here too.
        # Hint 3: If you are tempted to copy-paste, that is expected --
        #   in interview time budgets, a small amount of duplication across
        #   these three near-identical Q(s,a) loops is a reasonable
        #   trade-off; mention to the interviewer that in production code you
        #   would factor this into a single _q_value(env, v, s, a, gamma)
        #   helper.
        for s in range(self.env.n_states):
            qsa_list = []
            for a in range(self.env.n_actions):
                qsa = 0.0
                # TODO: compute qsa_list for all actions
                raise NotImplementedError("TODO")

            max_q = max(qsa_list)
            num_best_actions = sum(np.isclose(qsa_list, max_q))
            self.pi[s] = [
                1.0 / num_best_actions if np.isclose(q, max_q) else 0.0
                for q in qsa_list
            ]

        return self.pi


# --------------------------------------------------------------------------
# Utility for tests / README examples: roll out a greedy path from start.
# This part is given -- you do not need to modify it.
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
        outcomes = env.P[state][action]
        prob, next_state, _reward, _done = max(outcomes, key=lambda o: o[0])
        state = next_state
        path.append(state)
    return path
