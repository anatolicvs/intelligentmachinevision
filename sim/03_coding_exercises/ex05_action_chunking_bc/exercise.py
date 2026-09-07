"""Interview exercise: action-chunking behaviour cloning (ACT-style) on a 2-D
point-mass reach task.

INTERVIEWER FRAMING
--------------------
"We're going to implement a stripped-down version of the imitation-learning
pipeline you'd build for the arm: turn raw expert rollouts into a chunked BC
dataset, train an MLP that predicts a short *sequence* of future actions
instead of one action at a time, and then execute it closed-loop with
temporal ensembling to smooth the seams between chunks. This mirrors what you
did in the course's hw3 (SO-100 arm), just on a toy 2-D point-mass so we can
iterate in seconds instead of minutes. I want to see how you reason about
normalization, chunk boundaries, and the compounding-error / multimodality
trade-off action chunking is solving."

TIME BUDGET: 15-25 minutes. A strong candidate:
  - gets Normalizer, build_valid_indices, and compute_delta_actions right
    quickly (these are "did you actually build this before" questions),
  - explains *why* chunk_size caps at end - chunk_size + 1 (no reading past
    the episode boundary) without being told,
  - writes the MLP -> flat head -> reshape pattern for ObstaclePolicy without
    hesitating, and knows MSE regression is a unimodal-Gaussian assumption,
  - gets a working end-to-end train loop with essentially the boilerplate
    from hw3/scripts/train.py,
  - derives the temporal_ensemble exponential-weighting formula from the
    stated property ("weight collapses onto the newest chunk as k -> inf")
    rather than needing it dictated,
  - closes with a systems-level remark connecting chunk_size to reactivity
    vs. compounding error, tying back to real deployment latency.

Fill in every function/class below with the same signature as solution.py.
Each TODO body currently raises NotImplementedError("TODO") -- replace it.
Do not change any signature, dataclass field, or docstring contract.

Dependencies allowed: python stdlib, numpy, torch. Nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

# ──────────────────────────────────────────────────────────────────────────
# Task constants (2-D point-mass reach) -- do not change these.
# ──────────────────────────────────────────────────────────────────────────
STATE_DIM = 4   # [x, y, goal_x, goal_y]
ACTION_DIM = 2  # [dx, dy]
WORKSPACE = 1.0          # positions sampled in [-WORKSPACE, WORKSPACE]^2
EXPERT_STEP = 0.15       # max expert step size per control tick
SUCCESS_THRESH = 0.05    # success = distance to goal below this
MAX_EPISODE_STEPS = 40   # scripted-expert / closed-loop episode horizon


# ──────────────────────────────────────────────────────────────────────────
# Normalizer
# ──────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Normalizer:
    """Feature-wise normalizer for states and actions (mean/std, std floored).

    Attributes:
        state_mean, state_std: (state_dim,) per-dimension statistics of states.
        action_mean, action_std: (action_dim,) per-dimension statistics of actions.
    """

    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray

    @staticmethod
    def _safe_std(std: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Floor std away from zero so a near-constant dimension doesn't blow up
        when we divide by it. Hint 1: np.maximum(std, eps)."""
        raise NotImplementedError("TODO")

    @classmethod
    def from_data(cls, states: np.ndarray, actions: np.ndarray) -> "Normalizer":
        """Compute per-dimension mean/std over axis 0 of ``states`` and ``actions``
        and return a Normalizer. Use ``cls._safe_std`` on both std arrays."""
        raise NotImplementedError("TODO")

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        """(state - state_mean) / state_std."""
        raise NotImplementedError("TODO")

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        """(action - action_mean) / action_std."""
        raise NotImplementedError("TODO")

    def denormalize_action(self, action: np.ndarray) -> np.ndarray:
        """action * action_std + action_mean. Must invert normalize_action exactly."""
        raise NotImplementedError("TODO")


# ──────────────────────────────────────────────────────────────────────────
# Delta actions from raw states (as in scripts/compute_actions.py)
# ──────────────────────────────────────────────────────────────────────────
def compute_delta_actions(
    states: np.ndarray, episode_ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive per-step delta actions a_t = s_{t+1} - s_t from raw rollout states.

    For each episode of length L we keep L - 1 transitions (the last state of an
    episode has no successor to form an action from). Episodes with L < 2 are
    dropped entirely.

    Args:
        states: (N, D) raw states concatenated across episodes.
        episode_ends: (M,) cumulative end index (exclusive) of each episode, e.g.
            episode_ends=[5, 8, 30] means episode 0 is states[0:5], episode 1 is
            states[5:8], episode 2 is states[8:30].

    Returns:
        out_states: (N', D) states with the last step of every episode removed.
        out_actions: (N', D) delta actions, out_actions[i] = states[i+1] - states[i]
            within the same episode.
        out_episode_ends: (M',) cumulative end indices for the trimmed data
            (episodes with L < 2 are absent, so M' <= M).

    Hint 1: episode starts are ``np.concatenate(([0], episode_ends[:-1]))``.
    Hint 2: for one episode ``ep = states[start:end]``, the trimmed states are
        ``ep[:-1]`` and the actions are ``ep[1:] - ep[:-1]`` -- vectorized, no
        inner Python loop needed for a single episode.
    Hint 3: accumulate a running trimmed-length counter to build the new
        episode_ends, exactly like the ``running`` counter pattern used for the
        original ``episode_ends``.
    """
    raise NotImplementedError("TODO")


# ──────────────────────────────────────────────────────────────────────────
# Valid chunk-start indices
# ──────────────────────────────────────────────────────────────────────────
def build_valid_indices(episode_ends: np.ndarray, chunk_size: int) -> np.ndarray:
    """Return flat indices where a full action chunk of length ``chunk_size`` fits.

    For each episode [start, end) we keep indices start ... (end - chunk_size),
    inclusive, so that ``actions[t : t + chunk_size]`` never crosses an episode
    boundary. Episodes shorter than ``chunk_size`` contribute no indices.

    Hint 1: per episode, the last valid start is ``end - chunk_size``; if that's
        less than ``start`` the episode is too short and contributes nothing.
    Hint 2: ``range(start, last_start + 1)`` gives every valid start for one
        episode (inclusive of last_start).
    Hint 3: concatenate all per-episode index lists into one flat
        ``np.ndarray`` of dtype ``int64``.
    """
    raise NotImplementedError("TODO")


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
        """Store references and precompute ``self.indices`` via
        ``build_valid_indices``. Hint 1: this constructor should be almost all
        assignment, plus one call to build_valid_indices."""
        raise NotImplementedError("TODO")

    def __len__(self) -> int:
        raise NotImplementedError("TODO")

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Look up ``t = self.indices[idx]``, slice ``state = states[t]`` and
        ``action_chunk = actions[t : t + chunk_size]``, normalize both if a
        normalizer is set, and return them as float32 torch tensors.

        Hint 1: ``t = int(self.indices[idx])``.
        Hint 2: normalize state and action_chunk with the same Normalizer
            methods used elsewhere in this file -- the normalizer works
            element-wise so it applies fine to a (chunk_size, action_dim) array.
        Hint 3: ``torch.from_numpy(np.asarray(x, dtype=np.float32)).float()``.
        """
        raise NotImplementedError("TODO")


# ──────────────────────────────────────────────────────────────────────────
# Policy
# ──────────────────────────────────────────────────────────────────────────
class ObstaclePolicy(nn.Module):
    """MLP mapping a state to a full action chunk, trained with MSE.

    forward(state) -> (B, chunk_size, action_dim), reshaped from a flat
    (chunk_size * action_dim) head.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dim: int = 128,
    ) -> None:
        """Build a small MLP: state_dim -> hidden_dim -> hidden_dim ->
        (chunk_size * action_dim), with ReLU activations between layers.
        Store state_dim/action_dim/chunk_size as attributes (used by forward's
        reshape and by tests)."""
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """state: (B, state_dim) -> (B, chunk_size, action_dim).
        Hint 1: run the MLP to get a (B, chunk_size * action_dim) flat tensor.
        Hint 2: ``.view(-1, self.chunk_size, self.action_dim)`` reshapes it."""
        raise NotImplementedError("TODO")

    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """MSE between predicted and demonstrated action chunks (scalar tensor)."""
        raise NotImplementedError("TODO")

    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        """Regression policy: 'sampling' is just the deterministic forward pass."""
        raise NotImplementedError("TODO")


# ──────────────────────────────────────────────────────────────────────────
# Train / eval loops
# ──────────────────────────────────────────────────────────────────────────
def train_one_epoch(
    model: ObstaclePolicy,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """One pass over ``loader`` with gradient steps. Returns mean batch loss.

    Hint 1: ``model.train()`` first.
    Hint 2: for each (states, action_chunks) batch: move both to ``device``,
        zero the optimizer's gradients, compute ``model.compute_loss(...)``,
        call ``loss.backward()``, then ``optimizer.step()``.
    Hint 3: accumulate ``loss.item()`` and a batch counter, return the mean
        (guard against a zero-batch loader with ``max(n_batches, 1)``).
    """
    raise NotImplementedError("TODO")


@torch.no_grad()
def evaluate(model: ObstaclePolicy, loader, device: torch.device) -> float:
    """One pass over ``loader`` without gradient steps. Returns mean batch loss.
    Same structure as train_one_epoch but with ``model.eval()`` and no
    backward/optimizer step (the ``@torch.no_grad()`` decorator already
    disables autograd for you)."""
    raise NotImplementedError("TODO")


# ──────────────────────────────────────────────────────────────────────────
# ACT-style temporal ensembling
# ──────────────────────────────────────────────────────────────────────────
def temporal_ensemble(chunks_so_far: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Exponentially-weighted blend of overlapping chunk predictions for one timestep.

    At execution time, action chunking with re-planning every step (rather than
    every ``chunk_size`` steps) produces several *different* predictions for the
    same target timestep -- one from each recent inference call, each seeing a
    slightly different (more recent) observation. ACT (Zhao et al., 2023) blends
    them with exponentially decaying weight on older predictions instead of
    picking just one, trading a bit of latency for a much smoother trajectory.

    Args:
        chunks_so_far: (N, action_dim) array of N candidate actions for the
            SAME target timestep, ordered from newest (index 0, computed from the
            most recent observation) to oldest (index N-1).
        k: decay rate (>= 0). weight_i = exp(-k * i), then normalized to sum to 1.
            k = 0 -> uniform average over all N predictions.
            k -> inf -> all weight collapses onto the newest prediction (index 0).

    Returns:
        blended_action: (action_dim,) weighted average action.
        weights: (N,) the normalized weights used (sums to 1).

    Hint 1: ``idx = np.arange(N)``, ``raw = np.exp(-k * idx)``.
    Hint 2: normalize with ``weights = raw / raw.sum()`` -- this is exactly why
        the weights always sum to 1 regardless of k or N.
    Hint 3: the blended action is a weighted sum over axis 0:
        ``(weights[:, None] * chunks_so_far).sum(axis=0)``.
    """
    raise NotImplementedError("TODO")


# ──────────────────────────────────────────────────────────────────────────
# Synthetic point-mass expert data generation
# ──────────────────────────────────────────────────────────────────────────
def _scripted_expert_episode(rng: np.random.Generator) -> np.ndarray:
    """Roll out one scripted-expert episode; returns raw states (T, STATE_DIM).

    The expert steps directly toward the goal, capping each step at
    ``EXPERT_STEP`` and clipping to the remaining distance so it decelerates
    and stops near the goal instead of overshooting. The episode ends as soon
    as the point-mass is within ``SUCCESS_THRESH`` of the goal, or after
    ``MAX_EPISODE_STEPS`` ticks.

    Hint 1: sample ``pos`` and ``goal`` uniformly in [-WORKSPACE, WORKSPACE]^2;
        the first state row is ``np.concatenate([pos, goal])``.
    Hint 2: each step, ``to_goal = goal - pos``, ``dist = np.linalg.norm(to_goal)``;
        stop early if ``dist < SUCCESS_THRESH``.
    Hint 3: ``step_len = min(EXPERT_STEP, dist)``, move
        ``pos += (to_goal / dist) * step_len`` plus a little Gaussian noise
        (e.g. ``rng.normal(scale=0.01, size=2)``) for demo diversity.
    """
    raise NotImplementedError("TODO")


def _trim_last_per_episode(arr: np.ndarray, episode_ends: np.ndarray) -> np.ndarray:
    """Drop the last row of every episode (same trimming compute_delta_actions
    applies), used to keep the constant per-episode goal aligned with the
    trimmed (state, action) pairs. Hint: reuse the start/end looping pattern
    from build_valid_indices / compute_delta_actions."""
    raise NotImplementedError("TODO")


def generate_demonstrations(
    n_episodes: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic BC dataset from the scripted point-mass expert.

    Returns (states, actions, episode_ends) ready for ``ChunkDataset``, produced
    by first rolling out raw-state episodes and then deriving delta *position*
    actions with :func:`compute_delta_actions`. The action is only the 2-D
    position delta (the goal never moves within an episode, so it is excluded
    from the differenced array and re-attached afterwards via
    :func:`_trim_last_per_episode` to keep the policy input goal-conditioned).

    Hint 1: roll out ``n_episodes`` episodes with ``_scripted_expert_episode``,
        splitting each row into ``pos = ep_states[:, :2]`` and
        ``goal = ep_states[:, 2:]``, and build a raw ``episode_ends`` array
        exactly like ``generate_demonstrations``/``compute_delta_actions`` peers
        do (running cumulative length counter).
    Hint 2: call ``compute_delta_actions(raw_pos, raw_episode_ends)`` to get
        trimmed positions, actions, and the new episode_ends.
    Hint 3: call ``_trim_last_per_episode(raw_goal, raw_episode_ends)`` and
        concatenate ``[trimmed_pos, trimmed_goal]`` along axis 1 to rebuild the
        full (STATE_DIM,) state.
    """
    raise NotImplementedError("TODO")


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

    Hint 1: maintain ``pos`` and an action ``queue`` (a python list). Each
        step: if within SUCCESS_THRESH of goal, return True; if the queue is
        empty, build the normalized state, run
        ``model.sample_actions(state_tensor)`` under ``torch.no_grad()``,
        denormalize every row of the returned chunk and push them onto the
        queue.
    Hint 2: pop the next action off the front of the queue and add it to
        ``pos`` (this *is* the delta-action dynamics: pos_{t+1} = pos_t + a_t).
    Hint 3: after the loop, do a final distance check in case the last step
        landed inside the threshold without another queue-empty check.
    """
    raise NotImplementedError("TODO")


def evaluate_success_rate(
    model: ObstaclePolicy,
    normalizer: Normalizer,
    n_episodes: int,
    seed: int,
    device: torch.device,
) -> float:
    """Closed-loop success rate over ``n_episodes`` fresh random start/goal pairs.
    Hint: sample start/goal with a seeded ``np.random.default_rng(seed)``, call
    ``rollout_policy`` for each, and return successes / n_episodes."""
    raise NotImplementedError("TODO")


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
    """Generate data, train ObstaclePolicy, return (model, normalizer, history).

    Hint 1: seed torch with ``torch.manual_seed(seed)`` before building the
        dataset/model for determinism.
    Hint 2: ``generate_demonstrations`` -> ``Normalizer.from_data`` ->
        ``ChunkDataset`` -> a 90/10 train/val split of dataset indices -> an
        Adam optimizer -> a loop of ``train_one_epoch``/``evaluate`` for
        ``epochs`` iterations, recording both losses in a ``history`` dict.
    Hint 3: a loader can be as simple as a small class whose ``__iter__``
        yields ``(state_batch, action_batch)`` tensors sliced out of a
        pre-stacked tensor -- you do not need torch.utils.data.DataLoader.
    """
    raise NotImplementedError("TODO")
