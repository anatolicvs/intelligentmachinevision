from typing import Optional
import math
import torch
from torch import nn
import numpy as np
import infrastructure.pytorch_util as ptu

from typing import Callable, Optional, Sequence, Tuple, List

class QSMAgent(nn.Module):
    def __init__(
        self,
        observation_shape: Sequence[int],
        action_dim: int,

        make_actor,
        make_actor_optimizer,
        make_critic,
        make_critic_optimizer,

        discount: float,
        target_update_rate: float,
        alpha: float,
        inv_temp: float,
        flow_steps: int,
    ):
        super().__init__()

        self.action_dim = action_dim

        # Noise-prediction network eps_phi(s, a_t, t); the full DDPM chain with it is the policy pi_phi.
        self.actor = make_actor(observation_shape, action_dim)

        # Critic (ensemble of Q-functions) and target critic.
        self.critic = make_critic(observation_shape, action_dim)
        self.target_critic = make_critic(observation_shape, action_dim)
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = make_actor_optimizer(self.actor.parameters())
        self.critic_optimizer = make_critic_optimizer(self.critic.parameters())

        self.discount = discount
        self.target_update_rate = target_update_rate
        self.alpha = alpha
        self.inv_temp = inv_temp
        self.flow_steps = flow_steps

        betas = self.cosine_beta_schedule(flow_steps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1.0 - betas)
        self.register_buffer("alpha_hats", torch.cumprod(1.0 - betas, dim=0))

        self.to(ptu.device)

    def cosine_beta_schedule(self, timesteps, s: float = 0.08):
        """
        Cosine annealing beta schedule
        """
        # Nichol and Dhariwal (2021), with s = 0.08 as in the handout (page 9):
        # abar(t) = f(t) / f(0), f(t) = cos^2((t / T + s) / (1 + s) * pi / 2), beta_t = 1 - abar(t) / abar(t - 1).
        t = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
        f = torch.cos((t + s) / (1.0 + s) * math.pi / 2.0) ** 2
        alpha_bar = f / f[0]
        betas = 1.0 - alpha_bar[1:] / alpha_bar[:-1]
        return torch.clamp(betas, 0.0, 0.999).float()

    def _times(self, t_index: torch.Tensor) -> torch.Tensor:
        """The time input of the network: the step index divided by T, shape (..., 1)."""
        return (t_index.float() / self.flow_steps).unsqueeze(-1)

    @torch.compiler.disable
    def ddpm_sampler(self, observations: torch.Tensor, noise: torch.Tensor):
        """
        DDPM sampling
        """
        # Algorithm 2: x_T ~ N(0, I); for t = T-1, ..., 0: mean from eps, then add sigma_t z (no noise at the last step).
        # Each step ends with a clip to the action range [-1, 1], as in the public QSM code of the QAM paper.
        # Reason: the first step divides by sqrt(alpha_t) = sqrt(0.001). It multiplies each error of eps by 31.
        # The QSM term moves eps away from the true noise on purpose, so without the clip the chain leaves the range.
        x = noise
        b = x.shape[0]
        for t in range(self.flow_steps - 1, -1, -1):
            t_index = torch.full((b,), t, device=x.device, dtype=torch.long)
            eps = self.actor(observations, x, self._times(t_index))
            alpha_t = self.alphas[t]
            alpha_hat_t = self.alpha_hats[t]
            mean = (x - (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_hat_t) * eps) / torch.sqrt(alpha_t)
            if t > 0:
                beta_tilde = (1.0 - self.alpha_hats[t - 1]) / (1.0 - alpha_hat_t) * self.betas[t]
                x = mean + torch.sqrt(beta_tilde) * torch.randn_like(x)
            else:
                x = mean
            x = torch.clamp(x, -1, 1)
        return x

    @torch.no_grad()
    def get_action(self, observation: torch.Tensor):
        """
        Used for evaluation.
        """
        observation = ptu.from_numpy(np.asarray(observation))[None]
        noise = torch.randn((1, self.action_dim), device=observation.device)
        return ptu.to_numpy(self.ddpm_sampler(observation, noise))[0]

    def update_q(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
    ) -> dict:
        """
        Update Critic
        """
        # y = r + gamma (1 - d) min_i Qbar_i(s', a'), a' from the full DDPM chain at s'.
        with torch.no_grad():
            noise = torch.randn_like(actions)
            next_actions = self.ddpm_sampler(next_observations, noise)
            next_q = self.target_critic(next_observations, next_actions).min(dim=0).values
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

    @torch.compiler.disable
    def update_actor(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ):
        """
        Update the actor
        """
        b = actions.shape[0]
        t_index = torch.randint(0, self.flow_steps, (b,), device=actions.device)
        alpha_hat = self.alpha_hats[t_index].unsqueeze(-1)
        noise = torch.randn_like(actions)
        noisy_actions = torch.sqrt(alpha_hat) * actions + torch.sqrt(1.0 - alpha_hat) * noise

        # Score of the critic at the noisy action: grad_a Q(s, a_t), mean of the ensemble, no gradient to the critic.
        a_req = noisy_actions.detach().requires_grad_(True)
        q = self.critic(observations, a_req).mean(dim=0)
        dq_da = torch.autograd.grad(q.sum(), a_req)[0].detach()

        eps = self.actor(observations, noisy_actions, self._times(t_index))
        # QSM term: -eps should point along eta * grad_a Q. DDPM term: eps should equal the true noise.
        qsm_loss = ((-eps - self.inv_temp * dq_da) ** 2).sum(dim=-1).mean()
        ddpm_loss = ((noise - eps) ** 2).sum(dim=-1).mean()
        loss = qsm_loss + self.alpha * ddpm_loss

        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()

        return {
            "total_loss": loss,
            "qsm_loss": qsm_loss,
            "ddpm_loss": ddpm_loss,
            "dq_da_norm": dq_da.norm(dim=-1).mean(),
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
        metrics_q = self.update_q(observations, actions, rewards, next_observations, dones)
        metrics_actor = self.update_actor(observations, actions)
        metrics = {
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
