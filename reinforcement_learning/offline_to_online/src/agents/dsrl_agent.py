from typing import Optional
import torch
from torch import nn
import numpy as np
import infrastructure.pytorch_util as ptu

from typing import Sequence


class DSRLAgent(nn.Module):
    """DSRL agent - https://arxiv.org/abs/2506.15799"""

    def __init__(
        self,
        observation_shape: Sequence[int],
        action_dim: int,

        make_bc_flow_actor,
        make_bc_flow_actor_optimizer,
        make_noise_actor,
        make_noise_actor_optimizer,
        make_critic,
        make_critic_optimizer,
        make_z_critic,
        make_z_critic_optimizer,

        discount: float,
        target_update_rate: float,
        flow_steps: int,
        noise_scale: float = 1.0,

        online_training: bool = False,
    ):
        super().__init__()

        self.action_dim = action_dim
        self.discount = discount
        self.target_update_rate = target_update_rate
        self.flow_steps = flow_steps
        self.noise_scale = noise_scale
        self.target_entropy = -action_dim

        # BC flow actor pi_BC(a | s, z) and its target copy (Polyak averaged), as in the QAM version of DSRL.
        self.bc_flow_actor = make_bc_flow_actor(observation_shape, action_dim)
        self.target_bc_flow_actor = make_bc_flow_actor(observation_shape, action_dim)
        self.target_bc_flow_actor.load_state_dict(self.bc_flow_actor.state_dict())

        # Noise policy pi_z(z | s): a tanh Gaussian over the latent noise, so sigma_z * z lies in [-sigma_z, sigma_z].
        self.noise_actor = make_noise_actor(observation_shape, action_dim)

        # Action critic Q(s, a) with target copy, and noise critic Q_z(s, z).
        self.critic = make_critic(observation_shape, action_dim)
        self.target_critic = make_critic(observation_shape, action_dim)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.z_critic = make_z_critic(observation_shape, action_dim)

        # Learnable entropy coefficient alpha_eta, stored as log alpha.
        self.log_alpha = nn.Parameter(torch.zeros((), device=ptu.device))

        self.bc_flow_actor_optimizer = make_bc_flow_actor_optimizer(self.bc_flow_actor.parameters())
        self.noise_actor_optimizer = make_noise_actor_optimizer(self.noise_actor.parameters())
        self.critic_optimizer = make_critic_optimizer(self.critic.parameters())
        self.z_critic_optimizer = make_z_critic_optimizer(self.z_critic.parameters())
        self.alpha_optimizer = make_critic_optimizer([self.log_alpha])

        self.to(ptu.device)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.compiler.disable
    def sample_flow_actions(self, observations: torch.Tensor, noises: torch.Tensor) -> torch.Tensor:
        """Euler integration of BC flow from t=0 to t=1."""
        # The noise input decides the action: a fresh N(0, I) sample gives plain BC, the noise policy steers it.
        action = noises
        dt = 1.0 / self.flow_steps
        for i in range(self.flow_steps):
            times = torch.full((*action.shape[:-1], 1), i * dt, device=action.device)
            action = action + dt * self.target_bc_flow_actor(observations, action, times)
        return torch.clamp(action, -1, 1)

    @torch.no_grad()
    def sample_actions(self, observations: torch.Tensor) -> torch.Tensor:
        """Sample actions using noise policy for noise input to BC flow policy."""
        z = self.noise_actor(observations).rsample()  # under no_grad: same draw as sample(); CUDA-graph safe
        return self.sample_flow_actions(observations, self.noise_scale * z)

    @torch.no_grad()
    def deterministic_actions(self, observations: torch.Tensor) -> torch.Tensor:
        """The mode of the noise policy, pushed through the BC flow."""
        z = self.noise_actor(observations).base_dist.base_dist.mode.tanh()
        return self.sample_flow_actions(observations, self.noise_scale * z)

    def get_action(self, observation: np.ndarray):
        """Used for evaluation."""
        observation = ptu.from_numpy(np.asarray(observation))[None]
        return ptu.to_numpy(self.deterministic_actions(observation))[0]

    def get_exploration_action(self, observation: np.ndarray):
        """Used to collect online data: a sample of the noise policy."""
        observation = ptu.from_numpy(np.asarray(observation))[None]
        return ptu.to_numpy(self.sample_actions(observation))[0]

    def update_q(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
    ) -> dict:
        """Update critic"""
        # L(Q): a' = target BC flow at the steered noise sigma_z * z', z' ~ pi_z(s'); mean of the target critics.
        with torch.no_grad():
            next_actions = self.sample_actions(next_observations)
            next_q = self.target_critic(next_observations, next_actions).mean(dim=0)
            target = rewards + self.discount * (1.0 - dones) * next_q
        q = self.critic(observations, actions)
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

    def update_qz(self,
        observations: torch.Tensor,
        noises: Optional[torch.Tensor] = None,
    ) -> dict:
        """Update z_critic."""
        # L(Q_z): distill Q(s, pi_BC(s, z)) into Q_z(s, z) for z ~ N(0, I).
        if noises is None:
            noises = torch.randn((observations.shape[0], self.action_dim), device=observations.device)
        with torch.no_grad():
            bc_actions = self.sample_flow_actions(observations, noises)
            target = self.critic(observations, bc_actions).mean(dim=0)
        qz = self.z_critic(observations, noises)
        loss = ((qz - target[None]) ** 2).mean(dim=1).sum()

        self.z_critic_optimizer.zero_grad()
        loss.backward()
        self.z_critic_optimizer.step()

        return {
            "qz_loss": loss,
            "qz_mean": qz.mean(),
        }

    def update_actor(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> dict:
        """Update BC flow actor"""
        noise = torch.randn_like(actions)
        times = torch.rand((*actions.shape[:-1], 1), device=actions.device)
        interpolants = (1.0 - times) * noise + times * actions
        velocities = self.bc_flow_actor(observations, interpolants, times)
        loss = ((velocities - (actions - noise)) ** 2).mean(dim=-1).mean()

        self.bc_flow_actor_optimizer.zero_grad()
        loss.backward()
        self.bc_flow_actor_optimizer.step()

        return {
            "flow_loss": loss,
        }

    def update_noise_actor(self,
        observations: torch.Tensor,
    ) -> dict:
        """Update noise actor."""
        # Primal step of the entropy-constrained objective: E[alpha log pi_z(z|s) - Q_z(s, sigma_z z)].
        dist = self.noise_actor(observations)
        z = dist.rsample()
        log_probs = dist.log_prob(z)
        qz = self.z_critic(observations, self.noise_scale * z).mean(dim=0)
        loss = (self.alpha.detach() * log_probs - qz).mean()

        self.noise_actor_optimizer.zero_grad()
        loss.backward()
        self.noise_actor_optimizer.step()

        return {
            "noise_actor_loss": loss,
            "entropy": -log_probs.mean(),
            "z_abs_mean": z.abs().mean(),
        }

    def update_alpha(self, observations: Optional[torch.Tensor] = None) -> dict:
        """Update alpha."""
        # Dual step: L(alpha) = -alpha * (E[log pi_z] + H_target).
        with torch.no_grad():
            dist = self.noise_actor(observations)
            log_probs = dist.log_prob(dist.rsample())
        loss = -(self.alpha * (log_probs + self.target_entropy)).mean()

        self.alpha_optimizer.zero_grad()
        loss.backward()
        self.alpha_optimizer.step()

        return {
            "alpha_loss": loss,
            "alpha": self.alpha.detach(),
        }

    def update_target_critic(self) -> None:
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.target_critic.parameters()),
                list(self.critic.parameters()),
                self.target_update_rate,
            )

    def update_target_bc_flow_actor(self) -> None:
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.target_bc_flow_actor.parameters()),
                list(self.bc_flow_actor.parameters()),
                self.target_update_rate,
            )

    def update(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
        step: int,
    ):
        metrics_q = self.update_q(observations, actions, rewards, next_observations, dones)
        metrics_qz = self.update_qz(observations)
        metrics_actor = self.update_actor(observations, actions)
        metrics_noise_actor = self.update_noise_actor(observations)
        metrics_alpha = self.update_alpha(observations)
        metrics = {
            **{f"critic/{k}": v.detach() for k, v in metrics_q.items()},
            **{f"z_critic/{k}": v.detach() for k, v in metrics_qz.items()},
            **{f"actor/{k}": v.detach() for k, v in metrics_actor.items()},
            **{f"noise_actor/{k}": v.detach() for k, v in metrics_noise_actor.items()},
            **{f"alpha/{k}": v.detach() for k, v in metrics_alpha.items()},
        }

        self.update_target_critic()
        self.update_target_bc_flow_actor()

        return metrics
