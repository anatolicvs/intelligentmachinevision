"""
Reference solution for Exercise 2: DQN core building blocks.

Mirrors the API of hw4_reinforcement_learning/exercises/ex2_dqn.py from the
ETH robot-learning course, stripped down to the five pieces that are worth
testing in isolation: the replay buffer, the Q-network forward pass,
epsilon-greedy action selection, the vanilla DQN TD target, and the
Double-DQN TD target.

Dependencies: Python stdlib, numpy, torch. No mujoco / zarr / gymnasium /
scipy / pytest.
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
        self.buffer.append((state, action, reward, next_state, done))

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
        transitions = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*transitions)
        return (
            np.array(states, dtype=np.float32),
            actions,
            rewards,
            np.array(next_states, dtype=np.float32),
            dones,
        )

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
        h = torch.relu(self.fc1(x))
        return self.fc2(h)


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
    if np.random.random() < epsilon:
        return int(np.random.randint(action_dim))

    state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        q_values = q_net(state_t)
    return int(q_values.argmax(dim=1).item())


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
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device).view(-1, 1)
    dones_t = torch.as_tensor(dones, dtype=torch.float32, device=device).view(-1, 1)
    next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=device)

    with torch.no_grad():
        next_q_values = target_q_net(next_states_t)          # (B, A)
        max_next_q, _ = next_q_values.max(dim=1, keepdim=True)  # (B, 1)
        td_target = rewards_t + gamma * (1.0 - dones_t) * max_next_q

    return td_target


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
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device).view(-1, 1)
    dones_t = torch.as_tensor(dones, dtype=torch.float32, device=device).view(-1, 1)
    next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=device)

    with torch.no_grad():
        next_q_online = q_net(next_states_t)                       # (B, A)
        best_actions = next_q_online.argmax(dim=1, keepdim=True)   # (B, 1)

        next_q_target = target_q_net(next_states_t)                # (B, A)
        selected_q = next_q_target.gather(1, best_actions)         # (B, 1)

        td_target = rewards_t + gamma * (1.0 - dones_t) * selected_q

    return td_target
