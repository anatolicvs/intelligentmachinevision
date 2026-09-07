"""
Interview coding exercise 2: DQN core building blocks.

WHAT THE INTERVIEWER SAYS
--------------------------
"DQN is the simplest off-policy deep RL algorithm and it shows up constantly
as a building block or a baseline -- discrete-action policies, autonomous
data-collection rollouts that need to explore efficiently, offline RL
warm-starts. I want to see that you can implement its five moving parts from
memory and that you actually understand *why* each one is there, not just
that you can copy the update rule. Implement the five TODOs below. We'll
talk through your design choices as you go, then I'll ask you to reason
about failure modes."

TIME BUDGET: 15-25 minutes.

WHAT A STRONG SOLUTION SHOWS
-----------------------------
- Correct, idiomatic PyTorch (no graph leaks into the target computation,
  correct tensor shapes and dtypes).
- Clear articulation, while coding, of *why* each piece exists: replay
  buffer breaks temporal correlation and reuses data; target network turns a
  moving bootstrap target into a sequence of stable regressions; Double DQN
  decouples action selection from action evaluation to fight overestimation.
- Attention to shapes: actions must be `.gather`-indexed as (batch, 1) int64
  tensors, `done` must zero out the bootstrap term at terminal transitions,
  and the target must be computed under `torch.no_grad()` (or `.detach()`)
  so gradients never flow through it.
- A candidate who instinctively asks "what happens if I forget the target
  network?" or "what does this cost me on a real robot where samples are
  expensive?" is operating at the systems level this role needs.

This mirrors hw4_reinforcement_learning/exercises/ex2_dqn.py from the ETH
robot-learning course (CartPole), reduced to a tiny 1-D toy MDP so unit
tests run in well under a second and the fix for each TODO is unambiguous.

Implement every function/class below. Fill in each TODO body; do not change
any signature, since the test suite calls these exact names.
"""

from __future__ import annotations

import collections
import random
from typing import Deque, Tuple

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Replay buffer
# --------------------------------------------------------------------------- #
class ReplayBuffer:
    """
    Experience replay buffer for off-policy reinforcement learning.

    Stores transitions (state, action, reward, next_state, done) in a
    fixed-capacity FIFO ring buffer (a deque). Sampling breaks the temporal
    correlation between consecutive transitions and lets each transition be
    reused across many gradient steps, which is what makes off-policy
    algorithms like DQN sample-efficient relative to on-policy methods.
    """

    def __init__(self, capacity: int) -> None:
        """
        Args:
            capacity: maximum number of transitions to store. Once full,
                adding a new transition evicts the oldest one (FIFO).
        """
        self.buffer: Deque[Tuple] = collections.deque(maxlen=capacity)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """
        Store one transition.

        Args:
            state: shape (state_dim,)
            action: index of the discrete action taken
            reward: scalar reward received after the action
            next_state: shape (state_dim,)
            done: whether next_state is terminal
        """
        # Hint 1: this is a one-liner. `collections.deque` already handles
        # the fixed-capacity FIFO eviction for you via `maxlen`.
        raise NotImplementedError("TODO")

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, tuple, tuple, np.ndarray, tuple]:
        """
        Sample a random mini-batch of transitions, without replacement.

        Args:
            batch_size: number of transitions to draw

        Returns:
            states: np.ndarray, shape (batch_size, state_dim), dtype float32
            actions: tuple of length batch_size
            rewards: tuple of length batch_size
            next_states: np.ndarray, shape (batch_size, state_dim), dtype float32
            dones: tuple of length batch_size
        """
        # Hint 2: `random.sample(self.buffer, batch_size)` gives a list of
        # (state, action, reward, next_state, done) tuples. `zip(*...)`
        # transposes that list of tuples into five parallel tuples. Wrap the
        # state / next_state tuples in `np.array(..., dtype=np.float32)`.
        raise NotImplementedError("TODO")

    def size(self) -> int:
        """Current number of stored transitions."""
        return len(self.buffer)


# --------------------------------------------------------------------------- #
# Q-network
# --------------------------------------------------------------------------- #
class QNet(nn.Module):
    """
    Q-network with one hidden layer: Linear -> ReLU -> Linear.

    Maps a batch of states to Q-values for every discrete action.
    """

    def __init__(self, state_dim: int, hidden_dim: int, action_dim: int) -> None:
        """
        Args:
            state_dim: dimension of the state vector
            hidden_dim: number of hidden units
            action_dim: number of discrete actions
        """
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: shape (batch_size, state_dim)

        Returns:
            torch.Tensor, shape (batch_size, action_dim): Q-values for every
            action, in the same order as the action index.
        """
        # Hint 1: two lines. `fc1` then a ReLU, then `fc2`. No activation
        # after `fc2` -- Q-values are unbounded real numbers, not squashed
        # to [0, 1] or similar.
        raise NotImplementedError("TODO")


# --------------------------------------------------------------------------- #
# Epsilon-greedy action selection
# --------------------------------------------------------------------------- #
def take_action(
    q_net: QNet,
    state: np.ndarray,
    epsilon: float,
    action_dim: int,
    device: torch.device,
) -> int:
    """
    Select an action with an epsilon-greedy policy.

    With probability `epsilon`, return a uniformly random action (exploration).
    Otherwise, return argmax_a Q(state, a) under the online network
    (exploitation).

    Args:
        q_net: the online Q-network
        state: shape (state_dim,)
        epsilon: exploration probability, in [0, 1]
        action_dim: number of discrete actions
        device: torch device the network lives on

    Returns:
        int: the selected action index
    """
    # Hint 2: draw one `np.random.random()`. If it is below `epsilon`,
    # return `np.random.randint(action_dim)`. Otherwise convert `state` to a
    # torch tensor of shape (1, state_dim) on `device`, run it through
    # `q_net` under `torch.no_grad()`, and take `.argmax(dim=1)`.
    raise NotImplementedError("TODO")


# --------------------------------------------------------------------------- #
# TD targets
# --------------------------------------------------------------------------- #
def compute_td_target(
    target_q_net: QNet,
    rewards: np.ndarray,
    next_states: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Vanilla DQN TD target (Mnih et al., 2015):

        y_i = r_i + gamma * (1 - done_i) * max_a' Q_target(s'_i, a')

    Both action selection (the argmax/max) and action evaluation (the Q-value
    looked up) use the *same* target network. This is what causes the
    overestimation bias that Double DQN addresses.

    Args:
        target_q_net: the target (slow-moving) Q-network
        rewards: shape (batch_size,)
        next_states: shape (batch_size, state_dim)
        dones: shape (batch_size,), 0/1 or bool, 1 means terminal
        gamma: discount factor
        device: torch device

    Returns:
        torch.Tensor, shape (batch_size, 1): the regression targets, detached
        from the autograd graph (no gradient should flow through the target).
    """
    # Hint 3: convert rewards/dones to float tensors of shape (B, 1) and
    # next_states to shape (B, state_dim). Under `torch.no_grad()`, run
    # `target_q_net(next_states)` -> (B, A), take `.max(dim=1, keepdim=True)`
    # to get (B, 1), then combine as
    # `rewards + gamma * (1 - dones) * max_next_q`.
    raise NotImplementedError("TODO")


def compute_double_dqn_target(
    q_net: QNet,
    target_q_net: QNet,
    rewards: np.ndarray,
    next_states: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Double DQN TD target (van Hasselt, Guez & Silver, 2016):

        a* = argmax_a Q_online(s'_i, a)
        y_i = r_i + gamma * (1 - done_i) * Q_target(s'_i, a*)

    Action *selection* uses the online network, action *evaluation* uses the
    target network. Decoupling the two removes the systematic upward bias of
    taking a max over noisy Q-estimates (Jensen's inequality: E[max] >=
    max[E]), because it is now unlikely that the same noise that made an
    action look best under the online net also makes it look best under the
    (differently-noisy) target net.

    Args:
        q_net: the online Q-network (used only for action selection here)
        target_q_net: the target Q-network (used for action evaluation)
        rewards: shape (batch_size,)
        next_states: shape (batch_size, state_dim)
        dones: shape (batch_size,), 0/1 or bool, 1 means terminal
        gamma: discount factor
        device: torch device

    Returns:
        torch.Tensor, shape (batch_size, 1): the regression targets, detached
        from the autograd graph.
    """
    # Hint 3 (continued): same setup as compute_td_target, but split the max
    # in two: `best_actions = q_net(next_states).argmax(dim=1, keepdim=True)`
    # (online net picks the action), then
    # `target_q_net(next_states).gather(1, best_actions)` (target net scores
    # that specific action). Everything still under `torch.no_grad()`.
    raise NotImplementedError("TODO")
