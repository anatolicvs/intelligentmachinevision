from typing import Optional
import torch
from torch import nn
import numpy as np
import infrastructure.pytorch_util as ptu

from typing import Callable, Optional, Sequence, Tuple, List


class IFQLAgent(nn.Module):
    def __init__(
        self,
        observation_shape: Sequence[int],
        action_dim: int,

        make_actor_flow,
        make_actor_flow_optimizer,
        make_critic,
        make_critic_optimizer,
        make_value,
        make_value_optimizer,

        discount: float,
        target_update_rate: float,
        flow_steps: int,
        num_samples: int = 32,
        expectile: float = 0.9,
    ):
        super().__init__()

        self.action_dim = action_dim

        # Flow actor: a BC flow policy, trained with flow matching on the data (Eq. 14-15).
        self.actor_flow = make_actor_flow(observation_shape, action_dim)

        # Critic (ensemble of Q-functions), target critic and value function V(s).
        self.critic = make_critic(observation_shape, action_dim)
        self.target_critic = make_critic(observation_shape, action_dim)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.value = make_value(observation_shape)

        self.actor_flow_optimizer = make_actor_flow_optimizer(self.actor_flow.parameters())
        self.critic_optimizer = make_critic_optimizer(self.critic.parameters())
        self.value_optimizer = make_value_optimizer(self.value.parameters())

        self.discount = discount
        self.target_update_rate = target_update_rate
        self.flow_steps = flow_steps
        self.num_samples = num_samples
        self.expectile = expectile

    @staticmethod
    def expectile_loss(adv: torch.Tensor, expectile: float) -> torch.Tensor:
        """
        Compute the expectile loss for IFQL
        """
        # adv = Q - V. Eq. (11) with x = V - Q = -adv: weight |tau - 1(x > 0)| = |tau - 1(adv < 0)|.
        # V below Q (adv > 0) costs tau, V above Q costs 1 - tau: V moves to the tau-expectile of Q.
        weight = torch.abs(expectile - (adv < 0).float())
        return weight * adv ** 2

    @torch.compile
    def update_value(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> dict:
        """
        Update value function
        """
        with torch.no_grad():
            q = self.target_critic(observations, actions).min(dim=0).values
        v = self.value(observations)
        loss = self.expectile_loss(q - v, self.expectile).mean()

        self.value_optimizer.zero_grad()
        loss.backward()
        self.value_optimizer.step()

        return {
            "v_loss": loss,
            "v_mean": v.mean(),
            "v_max": v.max(),
            "v_min": v.min(),
        }

    @torch.no_grad()
    def sample_actions(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Rejection / best-of-n sampling using the flow policy and critic.

        We:
          1. Sample multiple candidate actions via the BC flow.
          2. Evaluate them with the critic.
          3. Pick the action with the highest Q-value.
        """
        b = observations.shape[0]
        n = self.num_samples
        obs_rep = observations.repeat_interleave(n, dim=0)  # (B * N, D): N copies of each state
        noise = torch.randn((b * n, self.action_dim), device=observations.device)
        candidates = self.get_flow_action(obs_rep, noise)  # (B * N, A)
        values = self.critic(obs_rep, candidates).min(dim=0).values.reshape(b, n)  # Algorithm 1: min over the ensemble
        best = values.argmax(dim=1)
        return candidates.reshape(b, n, self.action_dim)[torch.arange(b, device=observations.device), best]

    def get_action(self, observation: np.ndarray):
        """
        Used for evaluation.
        """
        observation = ptu.from_numpy(np.asarray(observation))[None]
        action = self.sample_actions(observation)
        return ptu.to_numpy(action)[0]

    @torch.compile
    def get_flow_action(self, observation: torch.Tensor, noise: torch.Tensor):
        """
        Compute the flow action using Euler integration for `self.flow_steps` steps.
        """
        action = noise
        dt = 1.0 / self.flow_steps
        for i in range(self.flow_steps):
            times = torch.full((*action.shape[:-1], 1), i * dt, device=action.device)
            action = action + dt * self.actor_flow(observation, action, times)
        return torch.clamp(action, -1, 1)

    @torch.compile
    def update_q(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
    ) -> dict:
        """
        Update Q(s, a) using the learned value function for bootstrapping,
        as in IFQL / IQL-style critic training.
        """
        # Eq. (10): target r + gamma * V(s'), no action at s' (no query outside the data).
        with torch.no_grad():
            target = rewards + self.discount * (1.0 - dones) * self.value(next_observations)
        q = self.critic(observations, actions)  # (2, B)
        loss = ((q - target[None]) ** 2).mean(dim=1).sum()

        self.critic_optimizer.zero_grad()
        loss.backward()
        self.critic_optimizer.step()

        return {
            "q_loss": loss,
            "q_mean": q.mean(),
            "q_max": q.max(),
            "q_min": q.min(),
        }


    @torch.compile
    def update_actor(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ):
        """
        Update the flow actor using the velocity matching loss.
        """
        noise = torch.randn_like(actions)
        times = torch.rand((*actions.shape[:-1], 1), device=actions.device)
        interpolants = (1.0 - times) * noise + times * actions
        velocities = self.actor_flow(observations, interpolants, times)
        loss = ((velocities - (actions - noise)) ** 2).mean(dim=-1).mean()

        self.actor_flow_optimizer.zero_grad()
        loss.backward()
        self.actor_flow_optimizer.step()

        return {
            "flow_loss": loss,
        }


    def update(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
        step: int,
    ):
        metrics_v = self.update_value(observations, actions)
        metrics_q = self.update_q(observations, actions, rewards, next_observations, dones)
        metrics_actor = self.update_actor(observations, actions)
        metrics = {
            **{f"value/{k}": v.detach() for k, v in metrics_v.items()},
            **{f"critic/{k}": v.detach() for k, v in metrics_q.items()},
            **{f"actor/{k}": v.detach() for k, v in metrics_actor.items()},
        }

        self.update_target_critic()

        return metrics

    def update_target_critic(self) -> None:
        # Polyak averaging: target <- (1 - tau) * target + tau * critic.
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.target_critic.parameters()),
                list(self.critic.parameters()),
                self.target_update_rate,
            )
