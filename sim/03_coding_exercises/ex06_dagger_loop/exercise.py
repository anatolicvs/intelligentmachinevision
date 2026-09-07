"""Interview exercise: implement the DAgger (and HG-DAgger) loop on a 2-D toy nav task.

WHAT THE INTERVIEWER SAYS
--------------------------
"Here's a tiny 2-D navigation environment: an agent has to get from near (0, 0) to
near (1, 1) around a circular obstacle. I've given you the environment, an oracle
expert that can label any state, a policy class, and a working behaviour-cloning
trainer. If you train the policy by plain BC on demonstrations from the *training*
obstacle distribution and then evaluate it on an *adversarial* obstacle distribution
(shifted much further off to one side -- think of it as an out-of-distribution test
set), it does clearly worse than in-distribution. That's covariate shift: the policy
only ever saw obstacle positions near the training mode, so once it drifts off that
manifold at eval time, its own errors take it somewhere it's never seen advice for,
and it has no idea what to do.

Your job: implement `dagger(...)`, the loop that fixes this by rolling the policy out
in the deployment distribution, relabelling every state it visits with the expert's
action, aggregating that into the training set, and retraining. Then implement a
metric for covariate shift itself, a beta schedule for the expert/policy rollout
mixture, and a human-gated variant (HG-DAgger) that only queries/relabels when the
policy disagrees with the expert by more than a threshold -- the practical version
you'd actually run when the 'expert' is a person at a keyboard, not a Python function."

TIME BUDGET: 15-25 minutes.

WHAT A STRONG SOLUTION SHOWS
-----------------------------
- Understands that DAgger's dataset is built from STATES THE POLICY VISITS, not
  states the expert would visit -- and that every visited state gets relabelled
  with the EXPERT's action, regardless of which action was actually executed to
  reach it (the mixture policy only decides what happens during data collection,
  never what the training label is).
- Retrains (warm-started, not from scratch) on the full AGGREGATED dataset every
  iteration, not just the newest batch -- catastrophic forgetting of the original
  demonstrations is a classic DAgger bug.
- Gets HG-DAgger's asymmetry right: unlike vanilla DAgger, states where the policy
  already agrees with the expert are neither executed-by-expert nor logged -- only
  disagreement (~"the human would have intervened here") produces new data. This is
  the actual mechanism in `dagger_eval.py` in the course repo: only takeover
  segments are written to disk.
- Can articulate, unprompted, why this loop is the fix for a policy that "looks
  great in validation loss but fails on the real robot" -- see the README's
  follow-up questions.

Same function/class signatures as `solution.py`. Fill in every body that raises
`NotImplementedError("TODO")`; everything else is working scaffolding you can call.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# --------------------------------------------------------------------------------
# Task constants (2-D navigation with a circular obstacle) -- given, do not change.
# --------------------------------------------------------------------------------
GOAL = np.array([1.0, 1.0])
START = np.array([0.0, 0.0])

OBSTACLE_RADIUS = 0.15      # collision if ||pos - obstacle|| < this
AVOIDANCE_MARGIN = 0.20     # the expert starts steering laterally within radius + margin
SUCCESS_THRESH = 0.10       # success if ||pos - goal|| < this
MAX_SPEED = 0.08            # per-step action is clipped to [-MAX_SPEED, MAX_SPEED] per axis
MAX_STEPS = 120             # episode horizon

TRAIN_OBSTACLE_CENTER = np.array([0.5, 0.35])
TRAIN_OBSTACLE_STD = 0.03

ADV_OBSTACLE_Y = 0.5
ADV_SHIFT = 0.28
ADV_OBSTACLE_STD = 0.03


# --------------------------------------------------------------------------------
# Environment -- given, working.
# --------------------------------------------------------------------------------
class ObstacleNavEnv:
    """2-D point-navigation environment with a circular obstacle.

    State: `np.ndarray` of shape (4,) = [agent_x, agent_y, obstacle_x, obstacle_y].
    Action: `np.ndarray` of shape (2,), a per-axis displacement, clipped to
        [-MAX_SPEED, MAX_SPEED] before being applied.
    """

    def __init__(self, mode: str = "train", max_steps: int = MAX_STEPS) -> None:
        if mode not in ("train", "adversarial"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self.max_steps = max_steps
        self.pos = START.copy()
        self.obstacle = TRAIN_OBSTACLE_CENTER.copy()
        self._rng = np.random.default_rng(0)
        self._t = 0

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        self._rng = np.random.default_rng(seed)
        self.pos = START + self._rng.normal(0.0, 0.01, size=2)
        self.obstacle = self._sample_obstacle()
        self._t = 0
        return self._state()

    def _sample_obstacle(self) -> np.ndarray:
        rng = self._rng
        if self.mode == "train":
            return TRAIN_OBSTACLE_CENTER + rng.normal(0.0, TRAIN_OBSTACLE_STD, size=2)
        u = rng.random()
        if u < 0.2:
            side = 0.0
        elif u < 0.6:
            side = 1.0
        else:
            side = -1.0
        center = np.array([0.5 + side * ADV_SHIFT, ADV_OBSTACLE_Y])
        return center + rng.normal(0.0, ADV_OBSTACLE_STD, size=2)

    def _state(self) -> np.ndarray:
        return np.concatenate([self.pos, self.obstacle]).astype(np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, bool, Dict[str, bool]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -MAX_SPEED, MAX_SPEED)
        self.pos = self.pos + action
        self._t += 1
        collision = bool(np.linalg.norm(self.pos - self.obstacle) < OBSTACLE_RADIUS)
        success = bool(np.linalg.norm(self.pos - GOAL) < SUCCESS_THRESH)
        timeout = (not success) and (not collision) and self._t >= self.max_steps
        done = collision or success or timeout
        info = {"success": success, "collision": collision, "timeout": timeout}
        return self._state(), done, info


# --------------------------------------------------------------------------------
# Oracle expert -- given, working. Can label ANY state, not just states along its
# own rollout: this is what makes "relabel visited states with expert actions"
# possible in DAgger below.
# --------------------------------------------------------------------------------
def _rot90(v: np.ndarray, sign: float) -> np.ndarray:
    return sign * np.array([-v[1], v[0]])


def _avoidance_side(obstacle: np.ndarray) -> float:
    d = GOAL - START
    o = obstacle - START
    cross = d[0] * o[1] - d[1] * o[0]
    return -1.0 if cross >= 0 else 1.0


def expert_action(state: np.ndarray) -> np.ndarray:
    """Analytic oracle: blend of (a) go straight at the goal and (b) steer tangent
    to the obstacle, weighted by how deep the agent is inside the avoidance margin.

    Args:
        state: shape (4,) = [agent_x, agent_y, obstacle_x, obstacle_y].
    Returns:
        action: shape (2,), unclipped (already <= MAX_SPEED in norm).
    """
    pos = state[:2]
    obstacle = state[2:4]
    to_goal = GOAL - pos
    dist_goal = float(np.linalg.norm(to_goal))
    if dist_goal < 1e-6:
        return np.zeros(2, dtype=np.float32)
    to_goal_unit = to_goal / dist_goal

    dist_obs = float(np.linalg.norm(obstacle - pos))
    danger = OBSTACLE_RADIUS + AVOIDANCE_MARGIN
    w = float(np.clip((danger - dist_obs) / AVOIDANCE_MARGIN, 0.0, 1.0))

    side = _avoidance_side(obstacle)
    goal_dir = (GOAL - START) / np.linalg.norm(GOAL - START)
    tangent = _rot90(goal_dir, side)

    direction = (1.0 - w) * to_goal_unit + w * tangent
    norm = np.linalg.norm(direction)
    if norm > 1e-8:
        direction = direction / norm
    speed = min(MAX_SPEED, dist_goal)
    return (direction * speed).astype(np.float32)


# --------------------------------------------------------------------------------
# Policy (MLP, behaviour cloning) -- given, working.
# --------------------------------------------------------------------------------
class BCPolicy(nn.Module):
    """Feed-forward MLP mapping state (4,) -> action (2,), tanh-squashed to
    [-MAX_SPEED, MAX_SPEED] per axis."""

    def __init__(self, state_dim: int = 4, hidden: int = 64, action_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
            nn.Tanh(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state) * MAX_SPEED


def policy_action_fn(policy: BCPolicy) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a `BCPolicy` as a `state -> action` numpy function (no_grad)."""

    def fn(state: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            return policy(s)[0].numpy()

    return fn


# --------------------------------------------------------------------------------
# Data collection / rollouts -- given, working.
# --------------------------------------------------------------------------------
def collect_expert_dataset(
    env: ObstacleNavEnv, expert_fn: Callable[[np.ndarray], np.ndarray], n_episodes: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Roll out the expert `n_episodes` times in `env`, recording every
    (state, expert_action) pair visited.

    Returns:
        states:  (N, 4) float32
        actions: (N, 2) float32
    """
    states: List[np.ndarray] = []
    actions: List[np.ndarray] = []
    for i in range(n_episodes):
        state = env.reset(seed=seed + i)
        for _ in range(env.max_steps):
            a = expert_fn(state)
            states.append(state)
            actions.append(np.asarray(a, dtype=np.float32))
            state, done, _info = env.step(a)
            if done:
                break
    return np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def rollout_episode(
    env: ObstacleNavEnv, action_fn: Callable[[np.ndarray], np.ndarray], seed: int
) -> Tuple[bool, np.ndarray]:
    """Run one episode under `action_fn`, returning (success, visited_states).

    `visited_states` are the states `action_fn` was actually queried on (shape
    (T, 4)), i.e. states *before* the corresponding action was applied -- the same
    convention as `collect_expert_dataset`.
    """
    state = env.reset(seed=seed)
    visited = []
    for _ in range(env.max_steps):
        visited.append(state)
        a = action_fn(state)
        state, done, info = env.step(a)
        if done:
            return bool(info["success"]), np.asarray(visited, dtype=np.float32)
    return False, np.asarray(visited, dtype=np.float32)


def evaluate_success_rate(
    env: ObstacleNavEnv, action_fn: Callable[[np.ndarray], np.ndarray], n_episodes: int = 200, seed0: int = 5000
) -> float:
    """Success rate of `action_fn` over `n_episodes` fresh resets of `env`."""
    successes = 0
    for i in range(n_episodes):
        ok, _ = rollout_episode(env, action_fn, seed0 + i)
        successes += int(ok)
    return successes / n_episodes


# --------------------------------------------------------------------------------
# Behaviour cloning -- given, working.
# --------------------------------------------------------------------------------
def train_bc(
    states: np.ndarray,
    actions: np.ndarray,
    policy: Optional[BCPolicy] = None,
    epochs: int = 500,
    lr: float = 2e-3,
    seed: int = 0,
) -> BCPolicy:
    """Full-batch MSE regression of `policy` onto (states, actions).

    If `policy` is given, training warm-starts from its current weights (used by
    the DAgger loop to retrain rather than start from scratch every iteration).
    Otherwise a freshly-initialized `BCPolicy` is created with `torch.manual_seed(seed)`.
    """
    if policy is None:
        torch.manual_seed(seed)
        policy = BCPolicy()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    s = torch.as_tensor(states, dtype=torch.float32)
    a = torch.as_tensor(actions, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        pred = policy(s)
        loss = torch.mean((pred - a) ** 2)
        loss.backward()
        opt.step()
    return policy


# --------------------------------------------------------------------------------
# TODO 1: covariate-shift metric
# --------------------------------------------------------------------------------
def covariate_shift(reference_states: np.ndarray, query_states: np.ndarray) -> float:
    """Mean nearest-neighbour distance from each `query_states` row to the closest
    row in `reference_states` -- a simple, standard proxy for how far a query
    distribution has drifted from a reference distribution.

    Hint 1: for each row of `query_states`, you need the distance to its single
        closest row in `reference_states` -- not the average distance to every
        reference row.
    Hint 2: numpy broadcasting can do this without a Python loop:
        `query[:, None, :] - reference[None, :, :]` gives every pairwise
        difference in one (N, M, D) array; a norm over the last axis then a min
        over the reference axis gives you the per-query nearest-neighbour distance.
    Hint 3: guard the degenerate case where either array is empty (return NaN
        rather than dividing by zero / indexing an empty axis).

    Args:
        reference_states: (M, D)
        query_states: (N, D)
    Returns:
        float, mean over query rows of min_j ||query_i - reference_j||_2.
    """
    raise NotImplementedError("TODO")


# --------------------------------------------------------------------------------
# TODO 2: beta schedule
# --------------------------------------------------------------------------------
def linear_beta_schedule(n_iters: int) -> np.ndarray:
    """Mixture weight beta_i for DAgger iteration i, linearly annealed from 1
    (pure expert -> plain BC on iteration 0) to 0 (pure policy rollout on the last
    iteration). Shape (n_iters,).

    Hint 1: iteration 0 should be beta=1.0 (so the very first DAgger iteration is
        just BC again -- a useful sanity check) and the LAST iteration should be
        beta=0.0 (pure policy rollout, the hardest test of what's been learned).
    Hint 2: handle n_iters <= 1 as a special case (nothing to linearly interpolate
        between) rather than dividing by zero.

    Returns:
        np.ndarray of shape (n_iters,), monotonically non-increasing, first
        element 1.0, last element 0.0 (when n_iters > 1).
    """
    raise NotImplementedError("TODO")


# --------------------------------------------------------------------------------
# TODO 3: DAgger
# --------------------------------------------------------------------------------
@dataclass
class DaggerHistory:
    dataset_size: List[int]
    beta: List[float]
    covariate_shift: List[float]


def dagger(
    env: ObstacleNavEnv,
    expert_fn: Callable[[np.ndarray], np.ndarray],
    policy: BCPolicy,
    n_iters: int,
    beta_schedule: np.ndarray,
    init_states: np.ndarray,
    init_actions: np.ndarray,
    n_episodes_per_iter: int = 15,
    epochs_per_iter: int = 300,
    seed: int = 42,
) -> Tuple[BCPolicy, np.ndarray, np.ndarray, DaggerHistory]:
    """Ross et al. (2011) DAgger.

    At iteration i, roll out `n_episodes_per_iter` episodes in `env` (the
    deployment / adversarial distribution) under a mixture behaviour policy that
    executes the expert action with probability `beta_schedule[i]` and the current
    policy's action otherwise. Every *visited* state is relabelled with the
    *expert's* action (the oracle can label any state, not just its own rollout),
    appended to the running dataset, and the policy is retrained (warm-started) on
    the full aggregated dataset.

    Hint 1: for each step, you need to compute BOTH `expert_fn(state)` and the
        current policy's action on `state` (use `policy_action_fn(policy)`) --
        one decides what label gets stored, the other is a candidate for what
        actually gets executed. Which is which is the whole point of the exercise.
    Hint 2: the action you EXECUTE (to get to the next state) should be the expert
        action with probability `beta_schedule[it]`, else the policy's action; the
        LABEL you store for the just-visited state should always be the expert
        action, independent of which one you executed.
    Hint 3: aggregate onto the FULL running dataset (`np.concatenate` new states
        onto everything collected so far, including `init_states`/`init_actions`)
        before calling `train_bc(..., policy=policy, ...)` with `policy` passed in
        so training warm-starts rather than reinitializing from scratch.

    Args:
        env: environment to roll out in (typically the adversarial/deployment env).
        expert_fn: state (4,) -> action (2,) oracle.
        policy: initial `BCPolicy` (e.g. one already trained by `train_bc`).
        n_iters: number of DAgger iterations.
        beta_schedule: shape (n_iters,), mixture weight per iteration (see
            `linear_beta_schedule`).
        init_states, init_actions: the initial (e.g. BC) dataset to aggregate onto.
        n_episodes_per_iter: rollouts collected per iteration.
        epochs_per_iter: BC gradient epochs after each aggregation.
        seed: seed for both rollout randomness and retraining.

    Returns:
        policy: the final retrained `BCPolicy`.
        states, actions: the final aggregated dataset, shapes (N, 4) and (N, 2).
        history: per-iteration bookkeeping (dataset size, beta used, and the
            covariate-shift of that iteration's newly-visited states relative to
            `init_states`).
    """
    raise NotImplementedError("TODO")


# --------------------------------------------------------------------------------
# TODO 4: HG-DAgger (human-gated variant)
# --------------------------------------------------------------------------------
@dataclass
class HGDaggerHistory:
    dataset_size: List[int]
    n_interventions: List[int]


def hg_dagger(
    env: ObstacleNavEnv,
    expert_fn: Callable[[np.ndarray], np.ndarray],
    policy: BCPolicy,
    n_iters: int,
    threshold: float,
    init_states: Optional[np.ndarray] = None,
    init_actions: Optional[np.ndarray] = None,
    n_episodes_per_iter: int = 15,
    epochs_per_iter: int = 300,
    seed: int = 42,
) -> Tuple[BCPolicy, np.ndarray, np.ndarray, HGDaggerHistory]:
    """Human-gated DAgger (HG-DAgger, Kelly et al. 2019): the POLICY drives every
    step. At each step we compare the policy's action to the expert's action
    (standing in for a human deciding whether to intervene); only when
    ||a_policy - a_expert|| > threshold do we (a) execute the expert action instead
    (the "takeover") and (b) log that (state, expert_action) pair. Steps where the
    policy is judged good enough are neither overridden nor logged -- exactly the
    `dagger_eval.py` behaviour where only takeover segments are written to the
    dataset.

    Hint 1: this is `dagger` with two changes: the action actually EXECUTED is
        chosen by a deviation threshold instead of a beta coin flip, and a state
        is added to the dataset ONLY on the steps where that threshold is
        exceeded (compare to vanilla DAgger, which logs every visited state).
    Hint 2: track how many steps triggered an intervention per iteration (this is
        `history.n_interventions`) -- it should tend to fall across iterations as
        the policy improves and needs fewer takeovers.
    Hint 3: handle the case where an iteration produces zero interventions (skip
        the concatenate/retrain for that iteration rather than concatenating an
        empty array of the wrong shape or retraining on nothing new).

    Args:
        env: environment to roll out in.
        expert_fn: state (4,) -> action (2,) oracle (stands in for the human).
        policy: initial `BCPolicy`.
        n_iters: number of intervention/retrain rounds.
        threshold: L2 deviation above which the expert takes over.
        init_states, init_actions: optional pre-existing dataset to build on
            (e.g. the original BC data); if None, starts from an empty dataset of
            the right shape.
        n_episodes_per_iter, epochs_per_iter, seed: as in `dagger`.

    Returns:
        policy, states, actions, history (dataset size and intervention count per
        iteration).
    """
    raise NotImplementedError("TODO")
