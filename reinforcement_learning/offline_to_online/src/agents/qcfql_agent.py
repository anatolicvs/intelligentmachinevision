"""Own method of Part III (lesson addition, not upstream): FQL on action chunks, with best-of-N chunk selection.

Three parts, each one switch:
  1. Action chunks (chunk_length = h): the BC flow, the one-step policy and the critic act on h actions at once.
     The critic backs up over h steps of data, Q(s_t, a_t..a_{t+h-1}) <- R + gamma^h Q(s_{t+h}, pi(s_{t+h})),
     so a sparse reward travels h steps per backup (Li, Zhou, Levine 2025, arXiv 2507.07969).
  2. Best-of-N (num_samples = N): the one-step policy proposes N chunks from N noise samples; the critic picks one.
  3. Symmetric sampling in the online phase (offline_ratio in the training script, Ball et al. 2023, arXiv 2302.02948).
With h = 1, N = 1 and offline_ratio = 0 the agent is the FQL agent of Part I.
"""
from typing import Optional, Sequence

import numpy as np
import torch

import infrastructure.pytorch_util as ptu
from agents.fql_agent import FQLAgent


class QCFQLAgent(FQLAgent):
    def __init__(
        self,
        observation_shape: Sequence[int],
        action_dim: int,

        make_bc_actor,
        make_bc_actor_optimizer,
        make_onestep_actor,
        make_onestep_actor_optimizer,
        make_critic,
        make_critic_optimizer,

        discount: float,
        target_update_rate: float,
        flow_steps: int,
        alpha: float,
        chunk_length: int = 5,
        num_samples: int = 16,
        online_alpha: Optional[float] = None,
    ):
        self.env_action_dim = action_dim
        self.chunk_length = chunk_length
        # The chunked process: one decision = h environment steps, so the discount of one decision is gamma^h.
        super().__init__(
            observation_shape, action_dim * chunk_length,
            make_bc_actor, make_bc_actor_optimizer, make_onestep_actor, make_onestep_actor_optimizer,
            make_critic, make_critic_optimizer,
            discount=discount ** chunk_length, target_update_rate=target_update_rate,
            flow_steps=flow_steps, alpha=alpha,
        )
        self.num_samples = num_samples
        self.online_alpha = online_alpha
        self._queue = []

    def reset(self) -> None:
        """Start of an episode: drop the rest of the current chunk."""
        self._queue = []

    def on_online_start(self) -> None:
        if self.online_alpha is not None:
            self.alpha = self.online_alpha

    @torch.no_grad()
    def sample_chunks(self, observations: torch.Tensor) -> torch.Tensor:
        """(B, D) -> (B, h * |A|): the best of N one-step chunks under the mean of the critics."""
        b, n = observations.shape[0], self.num_samples
        obs_rep = observations.repeat_interleave(n, dim=0)
        noise = torch.randn((b * n, self.action_dim), device=observations.device)
        candidates = torch.clamp(self.onestep_actor(obs_rep, noise), -1, 1)
        if n == 1:
            return candidates
        values = self.critic(obs_rep, candidates).mean(dim=0).reshape(b, n)
        best = values.argmax(dim=1)
        return candidates.reshape(b, n, self.action_dim)[torch.arange(b, device=observations.device), best]

    def get_action(self, observation: np.ndarray):
        """One environment action. A new chunk is computed every h steps and then played open loop."""
        if not self._queue:
            obs = ptu.from_numpy(np.asarray(observation, dtype=np.float32))[None]
            chunk = ptu.to_numpy(self.sample_chunks(obs))[0].reshape(self.chunk_length, self.env_action_dim)
            self._queue = list(chunk)
        return self._queue.pop(0)
