"""Samplers of action chunks for the own method of Part III (lesson addition, not upstream).

A chunk sample is h consecutive transitions of one trajectory, t, ..., t+h-1. The samplers return it in the form of
one transition of the "chunked" decision process, so that an FQL agent with action size h*|A| and discount gamma^h
trains on it without change:

    observations       s_t
    actions            a_t, ..., a_{t+h-1}, flattened to h*|A|
    rewards            R = sum_k gamma^k * alive_k * r_{t+k},  alive_k = prod_{j<k} (1 - d_{t+j})
    next_observations  s_{t+h}
    dones              1 - prod_{k<h} (1 - d_{t+k})   (1 if the task ends inside the chunk)

With h = 1 this is the ordinary transition (r_t, s_{t+1}, d_t).
"""
import numpy as np
import torch


def chunk_targets(rewards: torch.Tensor, dones: torch.Tensor, discount: float):
    """rewards, dones: (B, h). Returns the discounted chunk reward R (B,) and the chunk done flag (B,)."""
    h = rewards.shape[1]
    masks = 1.0 - dones
    alive = torch.cumprod(torch.cat([torch.ones_like(masks[:, :1]), masks[:, :-1]], dim=1), dim=1)
    gammas = discount ** torch.arange(h, device=rewards.device, dtype=rewards.dtype)
    chunk_reward = (gammas * alive * rewards).sum(dim=1)
    chunk_done = 1.0 - alive[:, -1] * masks[:, -1]
    return chunk_reward, chunk_done


def valid_starts(trajectory_ends: np.ndarray, h: int) -> np.ndarray:
    """Start indices t whose window t..t+h-1 lies inside one trajectory (no trajectory end in t..t+h-2)."""
    n = len(trajectory_ends)
    ends = np.concatenate([[0], np.cumsum(trajectory_ends.astype(np.int64))])
    t = np.arange(n - h + 1)
    return t[(ends[t + h - 1] - ends[t]) == 0]


class OfflineChunkSampler:
    """The offline dataset on the training device, sampled as chunks."""

    def __init__(self, dataset, chunk_length: int, discount: float, device):
        n = len(dataset)
        self.h = chunk_length
        self.discount = discount
        f = lambda x: torch.as_tensor(np.asarray(x[:n]), dtype=torch.float32, device=device)
        self.observations = f(dataset.observations)
        self.actions = f(dataset.actions)
        self.rewards = f(dataset.rewards)
        self.next_observations = f(dataset.next_observations)
        self.dones = f(dataset.dones)
        self.starts = torch.as_tensor(valid_starts(np.asarray(dataset.terminals[:n]), chunk_length), device=device)
        self.offsets = torch.arange(chunk_length, device=device)
        self.device = device

    def gather(self, starts: torch.Tensor) -> dict:
        idx = starts[:, None] + self.offsets[None]  # (B, h)
        reward, done = chunk_targets(self.rewards[idx], self.dones[idx], self.discount)
        return {
            "observations": self.observations[starts],
            "actions": self.actions[idx].reshape(len(starts), -1),
            "rewards": reward,
            "next_observations": self.next_observations[idx[:, -1]],
            "dones": done,
        }

    def sample(self, batch_size: int) -> dict:
        pick = torch.randint(0, len(self.starts), (batch_size,), device=self.device)
        return self.gather(self.starts[pick])


class OnlineChunkBuffer:
    """Replay buffer of the online phase that remembers episode ends and samples chunks inside one episode."""

    def __init__(self, capacity: int, chunk_length: int, discount: float):
        self.capacity = capacity
        self.h = chunk_length
        self.discount = discount
        self.size = 0
        self.observations = None
        self.starts = np.zeros(capacity, dtype=np.int64)
        self.num_starts = 0
        self.last_end = -1  # index of the last transition that ended an episode

    def __len__(self):
        return self.num_starts

    def insert(self, observation, action, reward, next_observation, done, episode_end):
        if self.observations is None:
            self.observations = np.zeros((self.capacity, len(observation)), dtype=np.float32)
            self.actions = np.zeros((self.capacity, len(action)), dtype=np.float32)
            self.rewards = np.zeros(self.capacity, dtype=np.float32)
            self.next_observations = np.zeros((self.capacity, len(next_observation)), dtype=np.float32)
            self.dones = np.zeros(self.capacity, dtype=np.float32)
        p = self.size
        assert p < self.capacity, "OnlineChunkBuffer does not wrap around"
        self.observations[p] = observation
        self.actions[p] = action
        self.rewards[p] = reward
        self.next_observations[p] = next_observation
        self.dones[p] = float(done)
        s = p - self.h + 1
        if s >= 0 and self.last_end < s:  # no episode end in s .. p-1
            self.starts[self.num_starts] = s
            self.num_starts += 1
        if episode_end:
            self.last_end = p
        self.size += 1

    def sample(self, batch_size: int, device) -> dict:
        starts = self.starts[np.random.randint(0, self.num_starts, size=batch_size)]
        idx = starts[:, None] + np.arange(self.h)[None]
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        reward, done = chunk_targets(t(self.rewards[idx]), t(self.dones[idx]), self.discount)
        return {
            "observations": t(self.observations[starts]),
            "actions": t(self.actions[idx].reshape(batch_size, -1)),
            "rewards": reward,
            "next_observations": t(self.next_observations[idx[:, -1]]),
            "dones": done,
        }
