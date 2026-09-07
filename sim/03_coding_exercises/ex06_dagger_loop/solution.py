"""Reference solution: DAgger on a 2-D obstacle-navigation toy task.

Mirrors the DAgger / HG-DAgger loop in `hw3_imitation_learning/scripts/dagger_eval.py`
and `scripts/compute_actions.py` (see the course-repo digest at
`sim/research_notes/repo_hw3_imitation_learning.md`), but at toy scale so it runs on
CPU in a few seconds with only numpy/torch, no MuJoCo/zarr.

Task: an agent starts near (0, 0) and must reach a goal near (1, 1) while avoiding a
circular obstacle placed between them. The obstacle's position distribution differs
between the training environment (`mode="train"`) and an adversarial evaluation
environment (`mode="adversarial"`) that shifts the obstacle far to one side -- the toy
analogue of hw3's `obstacle_mode="adversarial"` (train: obstacle x ~ N(0, 1cm);
adversarial: 20% centre / 40% +8cm / 40% -8cm). A behaviour-cloned policy trained only
on the training distribution has never seen an obstacle that far off-centre, so it
generalizes poorly there -- classic covariate shift. DAgger closes the gap by rolling
out the (mixture) policy in the deployment distribution, relabelling every visited
state with the *oracle* expert action, and aggregating.

Dependencies: Python stdlib, numpy, torch only. Deterministic given a seed.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# --------------------------------------------------------------------------------
# Task constants (2-D navigation with a circular obstacle)
# --------------------------------------------------------------------------------
GOAL = np.array([1.0, 1.0])
START = np.array([0.0, 0.0])

OBSTACLE_RADIUS = 0.15      # collision if ||pos - obstacle|| < this
AVOIDANCE_MARGIN = 0.20     # the expert starts steering laterally within radius + margin
SUCCESS_THRESH = 0.10       # success if ||pos - goal|| < this
MAX_SPEED = 0.08            # per-step action is clipped to [-MAX_SPEED, MAX_SPEED] per axis
MAX_STEPS = 120             # episode horizon

# Training distribution: obstacle centred off the start-goal diagonal (so the correct
# avoidance side is unambiguous), with small Gaussian noise.
TRAIN_OBSTACLE_CENTER = np.array([0.5, 0.35])
TRAIN_OBSTACLE_STD = 0.03

# Adversarial (deployment) distribution: obstacle recentred on the diagonal, then
# shifted left/right by a large offset most of the time -- an out-of-distribution
# obstacle position the BC policy never saw at train time. Mirrors hw3's
# 20% centre / 40% +shift / 40% -shift split.
ADV_OBSTACLE_Y = 0.5
ADV_SHIFT = 0.28
ADV_OBSTACLE_STD = 0.03


# --------------------------------------------------------------------------------
# Environment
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
        # adversarial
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
# Oracle expert (analytic, can label ANY state -- not just states along its own
# rollout). This is what makes DAgger's "relabel visited states with expert actions"
# step possible: no matter where the (mixture) policy has driven the agent, the
# expert can immediately say what the right action from there is.
# --------------------------------------------------------------------------------
def _rot90(v: np.ndarray, sign: float) -> np.ndarray:
    return sign * np.array([-v[1], v[0]])


def _avoidance_side(obstacle: np.ndarray) -> float:
    """Which side of the START->GOAL line the obstacle sits on (fixed per episode,
    since it only depends on the obstacle position, not on the agent's current
    position) -- this keeps the expert's avoidance direction consistent throughout
    an episode instead of flip-flopping as the agent moves."""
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
# Policy (MLP, behaviour cloning)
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
# Data collection / rollouts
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
# Behaviour cloning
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
# Covariate-shift metric
# --------------------------------------------------------------------------------
def covariate_shift(reference_states: np.ndarray, query_states: np.ndarray) -> float:
    """Mean nearest-neighbour distance from each `query_states` row to the closest
    row in `reference_states` -- a simple, standard proxy for how far a query
    distribution has drifted from a reference distribution.

    Args:
        reference_states: (M, D)
        query_states: (N, D)
    Returns:
        float, mean over query rows of min_j ||query_i - reference_j||_2.
    """
    ref = np.asarray(reference_states, dtype=np.float64)
    query = np.asarray(query_states, dtype=np.float64)
    if len(ref) == 0 or len(query) == 0:
        return float("nan")
    diffs = query[:, None, :] - ref[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    return float(dists.min(axis=1).mean())


# --------------------------------------------------------------------------------
# Beta schedule
# --------------------------------------------------------------------------------
def linear_beta_schedule(n_iters: int) -> np.ndarray:
    """Mixture weight beta_i for DAgger iteration i, linearly annealed from 1
    (pure expert -> plain BC on iteration 0) to 0 (pure policy rollout on the last
    iteration). Shape (n_iters,).
    """
    if n_iters <= 1:
        return np.ones(max(n_iters, 1))
    return np.array([1.0 - i / (n_iters - 1) for i in range(n_iters)])


# --------------------------------------------------------------------------------
# DAgger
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
    states, actions = init_states.copy(), init_actions.copy()
    rng = np.random.default_rng(seed)
    history = DaggerHistory(dataset_size=[], beta=[], covariate_shift=[])

    for it in range(n_iters):
        beta = float(beta_schedule[it])
        pi_fn = policy_action_fn(policy)

        new_states: List[np.ndarray] = []
        new_actions: List[np.ndarray] = []
        for _ in range(n_episodes_per_iter):
            ep_seed = int(rng.integers(0, 10**6))
            state = env.reset(seed=ep_seed)
            for _t in range(env.max_steps):
                a_expert = expert_fn(state)
                a_policy = pi_fn(state)
                a_exec = a_expert if rng.random() < beta else a_policy
                # DAgger's key move: label the VISITED state with the EXPERT action,
                # regardless of which action was actually executed to get there.
                new_states.append(state)
                new_actions.append(np.asarray(a_expert, dtype=np.float32))
                state, done, _info = env.step(a_exec)
                if done:
                    break

        new_states_arr = np.asarray(new_states, dtype=np.float32)
        new_actions_arr = np.asarray(new_actions, dtype=np.float32)
        states = np.concatenate([states, new_states_arr], axis=0)
        actions = np.concatenate([actions, new_actions_arr], axis=0)

        policy = train_bc(states, actions, policy=policy, epochs=epochs_per_iter, seed=seed + it + 1)

        history.dataset_size.append(len(states))
        history.beta.append(beta)
        history.covariate_shift.append(covariate_shift(init_states, new_states_arr))

    return policy, states, actions, history


# --------------------------------------------------------------------------------
# HG-DAgger (human-gated variant): relabel only when the policy deviates from the
# expert beyond a threshold, mirroring `dagger_eval.py`'s human-in-the-loop
# intervention logic (the human only takes over -- and only those steps are
# logged -- when the policy looks like it is about to fail).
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
    states = init_states.copy() if init_states is not None else np.zeros((0, 4), dtype=np.float32)
    actions = init_actions.copy() if init_actions is not None else np.zeros((0, 2), dtype=np.float32)
    rng = np.random.default_rng(seed)
    history = HGDaggerHistory(dataset_size=[], n_interventions=[])

    for it in range(n_iters):
        pi_fn = policy_action_fn(policy)
        new_states: List[np.ndarray] = []
        new_actions: List[np.ndarray] = []
        n_interventions = 0

        for _ in range(n_episodes_per_iter):
            ep_seed = int(rng.integers(0, 10**6))
            state = env.reset(seed=ep_seed)
            for _t in range(env.max_steps):
                a_policy = pi_fn(state)
                a_expert = expert_fn(state)
                deviation = float(np.linalg.norm(a_policy - a_expert))
                if deviation > threshold:
                    new_states.append(state)
                    new_actions.append(np.asarray(a_expert, dtype=np.float32))
                    n_interventions += 1
                    a_exec = a_expert
                else:
                    a_exec = a_policy
                state, done, _info = env.step(a_exec)
                if done:
                    break

        if new_states:
            states = np.concatenate([states, np.asarray(new_states, dtype=np.float32)], axis=0)
            actions = np.concatenate([actions, np.asarray(new_actions, dtype=np.float32)], axis=0)
            policy = train_bc(states, actions, policy=policy, epochs=epochs_per_iter, seed=seed + it + 1)

        history.dataset_size.append(len(states))
        history.n_interventions.append(n_interventions)

    return policy, states, actions, history
