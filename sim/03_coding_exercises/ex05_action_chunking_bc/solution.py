"""Reference solution: action-chunking behaviour cloning on a 2-D point-mass reach task.

Mirrors the structure of the ETH robot-learning course's hw3_imitation_learning:
    hw3/dataset.py    -> Normalizer, build_valid_indices, ChunkDataset
    hw3/model.py       -> ObstaclePolicy
    scripts/train.py   -> train_one_epoch, evaluate
    scripts/compute_actions.py -> compute_delta_actions
plus an ACT-style temporal_ensemble() for smoothing overlapping chunk predictions at
execution time (not present in the course repo; added here as an interview follow-up).

Dependencies: python stdlib, numpy, torch only. Deterministic given a seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

# ──────────────────────────────────────────────────────────────────────────
# Task constants (2-D point-mass reach)
# ──────────────────────────────────────────────────────────────────────────
STATE_DIM = 4   # [x, y, goal_x, goal_y]
ACTION_DIM = 2  # [dx, dy]
WORKSPACE = 1.0          # positions sampled in [-WORKSPACE, WORKSPACE]^2
EXPERT_STEP = 0.15       # max expert step size per control tick
SUCCESS_THRESH = 0.05    # success = final distance to goal below this
MAX_EPISODE_STEPS = 40   # scripted-expert / closed-loop episode horizon


# ──────────────────────────────────────────────────────────────────────────
# Normalizer
# ──────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Normalizer:
    """Feature-wise normalizer for states and actions (mean/std, std floored)."""

    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray

    @staticmethod
    def _safe_std(std: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Floor std away from zero so near-constant dimensions don't blow up."""
        return np.maximum(std, eps)

    @classmethod
    def from_data(cls, states: np.ndarray, actions: np.ndarray) -> "Normalizer":
        state_mean = states.mean(axis=0)
        state_std = cls._safe_std(states.std(axis=0))
        action_mean = actions.mean(axis=0)
        action_std = cls._safe_std(actions.std(axis=0))
        return cls(state_mean, state_std, action_mean, action_std)

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        return (state - self.state_mean) / self.state_std

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        return (action - self.action_mean) / self.action_std

    def denormalize_action(self, action: np.ndarray) -> np.ndarray:
        return action * self.action_std + self.action_mean


# ──────────────────────────────────────────────────────────────────────────
# Delta actions from raw states (as in scripts/compute_actions.py)
# ──────────────────────────────────────────────────────────────────────────
def compute_delta_actions(
    states: np.ndarray, episode_ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive per-step delta actions a_t = s_{t+1} - s_t from raw rollout states.

    For each episode of length L we keep L - 1 transitions (the last state of an
    episode has no successor to form an action from). Episodes with L < 2 are
    dropped entirely, exactly like ``compute_actions_for_episodes`` in the course
    repo's ``scripts/compute_actions.py``.

    Args:
        states: (N, D) raw states concatenated across episodes.
        episode_ends: (M,) cumulative end index (exclusive) of each episode.

    Returns:
        out_states: (N', D) states with the last step of every episode removed.
        out_actions: (N', D) delta actions, out_actions[i] = states[i+1] - states[i]
            within the same episode.
        out_episode_ends: (M',) cumulative end indices for the trimmed data
            (episodes with L < 2 are absent, so M' <= M).
    """
    starts = np.concatenate(([0], episode_ends[:-1]))
    out_states_list: list[np.ndarray] = []
    out_actions_list: list[np.ndarray] = []
    out_ends: list[int] = []
    running = 0

    for start, end in zip(starts, episode_ends, strict=True):
        ep = states[start:end]
        if ep.shape[0] < 2:
            continue
        out_states_list.append(ep[:-1])
        out_actions_list.append(ep[1:] - ep[:-1])
        running += ep.shape[0] - 1
        out_ends.append(running)

    out_states = np.concatenate(out_states_list, axis=0)
    out_actions = np.concatenate(out_actions_list, axis=0)
    out_episode_ends = np.asarray(out_ends, dtype=np.int64)
    return out_states, out_actions, out_episode_ends


# ──────────────────────────────────────────────────────────────────────────
# Valid chunk-start indices
# ──────────────────────────────────────────────────────────────────────────
def build_valid_indices(episode_ends: np.ndarray, chunk_size: int) -> np.ndarray:
    """Return flat indices where a full action chunk of length ``chunk_size`` fits.

    For each episode [start, end) we keep indices start ... (end - chunk_size),
    inclusive, so that ``actions[t : t + chunk_size]`` never crosses an episode
    boundary. Episodes shorter than ``chunk_size`` contribute no indices.
    """
    starts = np.concatenate(([0], episode_ends[:-1]))
    indices: list[int] = []
    for start, end in zip(starts, episode_ends, strict=True):
        last_start = end - chunk_size
        if last_start < start:
            continue
        indices.extend(range(start, last_start + 1))
    return np.asarray(indices, dtype=np.int64)


# ──────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────
class ChunkDataset:
    """Dataset of (state, action_chunk) pairs with a sliding window of size H.

    Plain Python class (no torch.utils.data.Dataset dependency needed): supports
    ``len(ds)`` and ``ds[idx]`` -> (state_tensor (S,), action_chunk_tensor (H, A)).
    """

    def __init__(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        episode_ends: np.ndarray,
        chunk_size: int,
        normalizer: Normalizer | None = None,
    ) -> None:
        self.states = states
        self.actions = actions
        self.chunk_size = chunk_size
        self.normalizer = normalizer
        self.indices = build_valid_indices(episode_ends, chunk_size)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = int(self.indices[idx])
        state = self.states[t]
        action_chunk = self.actions[t : t + self.chunk_size]

        if self.normalizer is not None:
            state = self.normalizer.normalize_state(state)
            action_chunk = self.normalizer.normalize_action(action_chunk)

        state_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).float()
        action_t = torch.from_numpy(np.asarray(action_chunk, dtype=np.float32)).float()
        return state_t, action_t


# ──────────────────────────────────────────────────────────────────────────
# Policy
# ──────────────────────────────────────────────────────────────────────────
class ObstaclePolicy(nn.Module):
    """MLP mapping a state to a full action chunk, trained with MSE.

    forward(state) -> (B, chunk_size, action_dim), reshaped from a flat
    (chunk_size * action_dim) head. Named ``ObstaclePolicy`` to mirror the
    course's single-cube-obstacle-scene policy class.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, chunk_size * action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """state: (B, state_dim) -> (B, chunk_size, action_dim)."""
        flat = self.net(state)
        return flat.view(-1, self.chunk_size, self.action_dim)

    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """MSE between predicted and demonstrated action chunks."""
        pred = self.forward(state)
        return nn.functional.mse_loss(pred, action_chunk)

    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        """Regression policy: 'sampling' is just the deterministic forward pass."""
        return self.forward(state)


# ──────────────────────────────────────────────────────────────────────────
# Train / eval loops
# ──────────────────────────────────────────────────────────────────────────
def train_one_epoch(
    model: ObstaclePolicy,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """One pass over ``loader`` with gradient steps. Returns mean batch loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    for states, action_chunks in loader:
        states = states.to(device)
        action_chunks = action_chunks.to(device)

        optimizer.zero_grad()
        loss = model.compute_loss(states, action_chunks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model: ObstaclePolicy, loader, device: torch.device) -> float:
    """One pass over ``loader`` without gradient steps. Returns mean batch loss."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for states, action_chunks in loader:
        states = states.to(device)
        action_chunks = action_chunks.to(device)
        loss = model.compute_loss(states, action_chunks)
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


# ──────────────────────────────────────────────────────────────────────────
# ACT-style temporal ensembling
# ──────────────────────────────────────────────────────────────────────────
def temporal_ensemble(chunks_so_far: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Exponentially-weighted blend of overlapping chunk predictions for one timestep.

    At execution time, action chunking with re-planning every step (rather than
    every ``chunk_size`` steps) produces several *different* predictions for the
    same target timestep -- one from each recent inference call, each seeing a
    slightly different (more recent) observation. ACT (Zhao et al., 2023) blends
    them with exponentially decaying weight instead of picking just one,
    trading a bit of latency for a much smoother trajectory.

    NOTE on indexing convention: this exercise puts the NEWEST prediction at
    index 0 (so k -> inf collapses onto the newest one) -- the intuitive
    reading of "trust recent information more." ACT's actual released
    reference implementation uses the OPPOSITE convention: index 0 is the
    OLDEST buffered prediction (w_0 = weight on the oldest prediction), so
    smaller decay rates there mean *faster* incorporation of new
    observations, not slower. Don't assume this exercise's indexing
    transfers to the paper's code as-is.

    Args:
        chunks_so_far: (N, action_dim) array of N candidate actions for the
            SAME target timestep, ordered from newest (index 0, computed from the
            most recent observation) to oldest (index N-1). [This exercise's
            convention -- see NOTE above for how ACT's released code differs.]
        k: decay rate (>= 0). weight_i = exp(-k * i), then normalized to sum to 1.
            k = 0 -> uniform average over all N predictions.
            k -> inf -> all weight collapses onto the newest prediction (index 0).

    Returns:
        blended_action: (action_dim,) weighted average action.
        weights: (N,) the normalized weights used (sums to 1).
    """
    chunks_so_far = np.asarray(chunks_so_far, dtype=np.float64)
    n = chunks_so_far.shape[0]
    idx = np.arange(n, dtype=np.float64)
    raw = np.exp(-k * idx)
    weights = raw / raw.sum()
    blended = (weights[:, None] * chunks_so_far).sum(axis=0)
    return blended.astype(np.float32), weights.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────
# Synthetic point-mass expert data generation
# ──────────────────────────────────────────────────────────────────────────
def _scripted_expert_episode(
    rng: np.random.Generator,
) -> np.ndarray:
    """Roll out one scripted-expert episode; returns raw states (T, STATE_DIM).

    The expert steps directly toward the goal, capping each step at
    ``EXPERT_STEP`` and clipping to the remaining distance so it decelerates
    and stops near the goal instead of overshooting (as a real teleop/scripted
    demonstrator would). The episode ends as soon as the point-mass is within
    ``SUCCESS_THRESH`` of the goal, or after ``MAX_EPISODE_STEPS`` ticks.
    """
    pos = rng.uniform(-WORKSPACE, WORKSPACE, size=2)
    goal = rng.uniform(-WORKSPACE, WORKSPACE, size=2)

    states = [np.concatenate([pos, goal])]
    for _ in range(MAX_EPISODE_STEPS - 1):
        to_goal = goal - pos
        dist = np.linalg.norm(to_goal)
        if dist < SUCCESS_THRESH:
            break
        step_len = min(EXPERT_STEP, dist)
        direction = to_goal / (dist + 1e-8)
        # Small heading noise so the dataset isn't perfectly on one line
        # (encourages the learned policy to generalize, not memorize).
        noise = rng.normal(scale=0.01, size=2)
        pos = pos + direction * step_len + noise
        states.append(np.concatenate([pos, goal]))

    return np.stack(states).astype(np.float32)


def _trim_last_per_episode(arr: np.ndarray, episode_ends: np.ndarray) -> np.ndarray:
    """Drop the last row of every episode, mirroring the trimming compute_delta_actions
    applies to the state it differences. Used to keep an auxiliary array (here: the
    constant per-episode goal) aligned with the trimmed (state, action) pairs."""
    starts = np.concatenate(([0], episode_ends[:-1]))
    kept = []
    for start, end in zip(starts, episode_ends, strict=True):
        if end - start < 2:
            continue
        kept.append(arr[start : end - 1])
    return np.concatenate(kept, axis=0)


def generate_demonstrations(
    n_episodes: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic BC dataset from the scripted point-mass expert.

    Returns (states, actions, episode_ends) ready for ``ChunkDataset``, produced
    by first rolling out raw-state episodes and then deriving delta *position*
    actions with :func:`compute_delta_actions`, exactly mirroring the course's
    two-stage "record states -> compute_actions.py" pipeline. The action is only
    the 2-D position delta (the goal never moves within an episode, so it is
    excluded from the differenced array and re-attached afterwards to keep the
    policy input goal-conditioned).
    """
    rng = np.random.default_rng(seed)
    raw_pos_list: list[np.ndarray] = []
    raw_goal_list: list[np.ndarray] = []
    raw_ends: list[int] = []
    running = 0
    for _ in range(n_episodes):
        ep_states = _scripted_expert_episode(rng)  # (T, STATE_DIM) = [pos(2), goal(2)]
        raw_pos_list.append(ep_states[:, :2])
        raw_goal_list.append(ep_states[:, 2:])
        running += ep_states.shape[0]
        raw_ends.append(running)

    raw_pos = np.concatenate(raw_pos_list, axis=0)
    raw_goal = np.concatenate(raw_goal_list, axis=0)
    raw_episode_ends = np.asarray(raw_ends, dtype=np.int64)

    trimmed_pos, actions, new_episode_ends = compute_delta_actions(raw_pos, raw_episode_ends)
    trimmed_goal = _trim_last_per_episode(raw_goal, raw_episode_ends)

    states = np.concatenate([trimmed_pos, trimmed_goal], axis=1)  # (N', STATE_DIM)
    return states, actions, new_episode_ends


# ──────────────────────────────────────────────────────────────────────────
# Closed-loop rollout / success evaluation
# ──────────────────────────────────────────────────────────────────────────
def rollout_policy(
    model: ObstaclePolicy,
    normalizer: Normalizer,
    goal: np.ndarray,
    start: np.ndarray,
    device: torch.device,
    max_steps: int = MAX_EPISODE_STEPS,
) -> bool:
    """Run one closed-loop episode: re-plan a chunk, execute it open-loop, repeat.

    Returns True if the point-mass reaches within ``SUCCESS_THRESH`` of ``goal``
    within ``max_steps`` control ticks.
    """
    model.eval()
    pos = start.copy()
    queue: list[np.ndarray] = []
    for _ in range(max_steps):
        if np.linalg.norm(goal - pos) < SUCCESS_THRESH:
            return True
        if not queue:
            state = np.concatenate([pos, goal]).astype(np.float32)
            norm_state = normalizer.normalize_state(state)
            with torch.no_grad():
                state_t = torch.from_numpy(norm_state).float().unsqueeze(0).to(device)
                chunk = model.sample_actions(state_t)[0].cpu().numpy()
            for row in chunk:
                queue.append(normalizer.denormalize_action(row))
        action = queue.pop(0)
        pos = pos + action
    return bool(np.linalg.norm(goal - pos) < SUCCESS_THRESH)


def evaluate_success_rate(
    model: ObstaclePolicy,
    normalizer: Normalizer,
    n_episodes: int,
    seed: int,
    device: torch.device,
) -> float:
    """Closed-loop success rate over ``n_episodes`` fresh random start/goal pairs."""
    rng = np.random.default_rng(seed)
    successes = 0
    for _ in range(n_episodes):
        start = rng.uniform(-WORKSPACE, WORKSPACE, size=2).astype(np.float32)
        goal = rng.uniform(-WORKSPACE, WORKSPACE, size=2).astype(np.float32)
        if rollout_policy(model, normalizer, goal, start, device):
            successes += 1
    return successes / n_episodes


# ──────────────────────────────────────────────────────────────────────────
# End-to-end training entry point (used by tests and README "how to run")
# ──────────────────────────────────────────────────────────────────────────
def train_point_mass_policy(
    seed: int = 0,
    n_episodes: int = 300,
    chunk_size: int = 4,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 2e-3,
    device: torch.device | None = None,
):
    """Generate data, train ObstaclePolicy, return (model, normalizer, history)."""
    if device is None:
        device = torch.device("cpu")
    torch.manual_seed(seed)

    states, actions, ep_ends = generate_demonstrations(n_episodes, seed)
    normalizer = Normalizer.from_data(states, actions)

    dataset = ChunkDataset(states, actions, ep_ends, chunk_size, normalizer=normalizer)

    n_val = max(1, int(0.1 * len(dataset)))
    n_train = len(dataset) - n_val
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(dataset), generator=generator).tolist()
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    def make_loader(idx_list: list[int], shuffle: bool):
        items = [dataset[i] for i in idx_list]

        class _ListLoader:
            def __iter__(self_inner):
                order = list(range(len(items)))
                if shuffle:
                    rng_local = np.random.default_rng(seed)
                    rng_local.shuffle(order)
                for start in range(0, len(order), batch_size):
                    batch_idx = order[start : start + batch_size]
                    s = torch.stack([items[i][0] for i in batch_idx])
                    a = torch.stack([items[i][1] for i in batch_idx])
                    yield s, a

        return _ListLoader()

    train_loader = make_loader(train_idx, shuffle=True)
    val_loader = make_loader(val_idx, shuffle=False)

    model = ObstaclePolicy(STATE_DIM, ACTION_DIM, chunk_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train": [], "val": []}
    for _ in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate(model, val_loader, device)
        history["train"].append(train_loss)
        history["val"].append(val_loss)

    return model, normalizer, history
