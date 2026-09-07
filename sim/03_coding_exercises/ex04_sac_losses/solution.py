"""
Reference solution for ex04_sac_losses.

Implements the core loss functions and update mechanics of Soft Actor-Critic
(SAC), mirroring hw4_reinforcement_learning/exercises/ex4_sac.py and
hw4_reinforcement_learning/rl/networks.py from the ETH robot-learning course.

Dependencies: Python standard library, numpy, torch only.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0
TANH_EPS = 1e-6


# --------------------------------------------------------------------------
# Small MLP building block (given, not part of the exercise)
# --------------------------------------------------------------------------
def build_mlp(
    input_dim: int,
    hidden_sizes: Sequence[int],
    output_dim: int,
    activation=nn.ReLU,
    output_activation=nn.Identity,
) -> nn.Sequential:
    """
    Build a simple feed-forward MLP: Linear -> activation, repeated for each
    hidden size, followed by a final Linear -> output_activation.
    """
    layers = []
    prev_dim = input_dim
    for hidden_dim in hidden_sizes:
        layers.append(nn.Linear(prev_dim, hidden_dim))
        layers.append(activation())
        prev_dim = hidden_dim
    layers.append(nn.Linear(prev_dim, output_dim))
    layers.append(output_activation())
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------
# Core piece 1: tanh-squashed Gaussian sampling with corrected log-prob
# --------------------------------------------------------------------------
def sample_with_logprob(mu: torch.Tensor, log_std: torch.Tensor):
    """
    Reparameterized sample from a tanh-squashed diagonal Gaussian.

    Sampling pipeline:
        u ~ Normal(mu, std),           std = exp(log_std)
        a = tanh(u)                    (squash into [-1, 1])

    The log-density of `a` under the induced distribution is obtained via
    the change-of-variables formula:
        log pi(a|s) = log N(u; mu, std) - log |da/du|
                    = log N(u; mu, std) - log(1 - tanh(u)^2)
    summed over action dimensions. A small epsilon avoids log(0) when
    tanh(u) is saturated at +-1.

    Args:
        mu (torch.Tensor): shape (..., act_dim), mean of the pre-squash Gaussian.
        log_std (torch.Tensor): shape (..., act_dim), log std of the pre-squash Gaussian.

    Returns:
        action (torch.Tensor): shape (..., act_dim), tanh-squashed action in [-1, 1].
        log_prob (torch.Tensor): shape (...,), corrected log pi(a|s), summed over
            the action dimension.
    """
    std = torch.exp(log_std)
    dist = Normal(mu, std)

    # Reparameterized sample: u = mu + std * eps, eps ~ N(0, 1), differentiable
    # w.r.t. mu and log_std (needed for the actor's policy-gradient-free update).
    u = dist.rsample()
    action = torch.tanh(u)

    log_prob = dist.log_prob(u)
    log_prob = log_prob - torch.log(1.0 - action.pow(2) + TANH_EPS)
    log_prob = log_prob.sum(dim=-1)

    return action, log_prob


# --------------------------------------------------------------------------
# Networks
# --------------------------------------------------------------------------
class QNet(nn.Module):
    """Action-value network Q(s, a)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        self.net = build_mlp(obs_dim + act_dim, hidden_sizes, 1)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act], dim=-1)
        return self.net(x).squeeze(-1)


class DoubleQNet(nn.Module):
    """Two independent Q-networks (Q1, Q2) for clipped double-Q learning."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        self.q1 = QNet(obs_dim, act_dim, hidden_sizes)
        self.q2 = QNet(obs_dim, act_dim, hidden_sizes)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        return self.q1(obs, act), self.q2(obs, act)


class SquashedGaussianActor(nn.Module):
    """
    Squashed Gaussian policy network for SAC.

    A shared trunk maps obs -> hidden features, then two linear heads produce
    the pre-squash Gaussian's mean and log-std. Sampling and the tanh
    log-prob correction are delegated to `sample_with_logprob`.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        self.net = build_mlp(obs_dim, hidden_sizes[:-1], hidden_sizes[-1])
        self.mu_layer = nn.Linear(hidden_sizes[-1], act_dim)
        self.log_std_layer = nn.Linear(hidden_sizes[-1], act_dim)

    def forward(self, obs: torch.Tensor):
        h = self.net(obs)
        mu = self.mu_layer(h)
        log_std = torch.clamp(self.log_std_layer(h), LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std

    def sample(self, obs: torch.Tensor):
        """Stochastic, reparameterized (action, log_prob) for training."""
        mu, log_std = self.forward(obs)
        return sample_with_logprob(mu, log_std)

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action (tanh of the mean) for evaluation/deployment."""
        mu, _ = self.forward(obs)
        return torch.tanh(mu)


# --------------------------------------------------------------------------
# Core piece 2: Polyak (soft) target update
# --------------------------------------------------------------------------
def polyak_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    """
    In-place Polyak averaging of `target`'s parameters toward `online`'s:
        target_param <- tau * online_param + (1 - tau) * target_param

    tau = 1.0 makes `target` an exact copy of `online`.
    tau = 0.0 leaves `target` unchanged.

    Args:
        target (nn.Module): network whose parameters are updated in place.
        online (nn.Module): network providing the new parameter values.
        tau (float): interpolation factor in [0, 1].
    """
    with torch.no_grad():
        for target_param, param in zip(target.parameters(), online.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)


# --------------------------------------------------------------------------
# SAC agent: assembles the core pieces into the full set of losses
# --------------------------------------------------------------------------
class SACCore:
    """
    Minimal SAC agent exposing the individual loss computations separately
    so each can be tested in isolation, plus an `update` that composes them
    into one gradient step (critic -> actor -> alpha -> target soft-update),
    exactly as in hw4's `SACAgent.update`.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: Sequence[int] = (64, 64),
        gamma: float = 0.99,
        tau: float = 0.005,
        init_alpha: float = 0.2,
        target_entropy: float | None = None,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
    ):
        self.act_dim = act_dim
        self.gamma = gamma
        self.tau = tau

        self.actor = SquashedGaussianActor(obs_dim, act_dim, hidden_sizes)
        self.critic = DoubleQNet(obs_dim, act_dim, hidden_sizes)
        self.critic_target = DoubleQNet(obs_dim, act_dim, hidden_sizes)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad = False

        self.target_entropy = (
            -float(act_dim) if target_entropy is None else float(target_entropy)
        )
        self.log_alpha = torch.tensor(
            float(torch.log(torch.tensor(init_alpha))), requires_grad=True
        )

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Stochastic action for environment interaction (no grad)."""
        with torch.no_grad():
            action, _ = self.actor.sample(obs)
        return action

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action for evaluation/deployment (no grad)."""
        with torch.no_grad():
            return self.actor.act_inference(obs)

    # ---- core piece 3: Bellman target with target critics -----------------
    def compute_target_q(
        self,
        next_obs: torch.Tensor,
        rew: torch.Tensor,
        done: torch.Tensor,
    ) -> torch.Tensor:
        """
        SAC Bellman target:
            y = r + gamma * (1 - done) *
                [ min(Q1_target(s', a'), Q2_target(s', a')) - alpha * log pi(a'|s') ]

        `a'` and `log pi(a'|s')` are sampled from the *current* (online) actor,
        but the Q-values are read from the *target* critics.

        Args:
            next_obs (torch.Tensor): shape (B, obs_dim).
            rew (torch.Tensor): shape (B,).
            done (torch.Tensor): shape (B,), 0/1 float.

        Returns:
            torch.Tensor: shape (B,), the Bellman target y.
        """
        next_action, next_logp = self.actor.sample(next_obs)
        q1_next, q2_next = self.critic_target(next_obs, next_action)
        q_next = torch.min(q1_next, q2_next) - self.alpha * next_logp
        target_q = rew + self.gamma * (1.0 - done) * q_next
        return target_q

    # ---- core piece 4: critic loss -----------------------------------------
    def compute_critic_loss(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
    ) -> torch.Tensor:
        """
        Mean of the two Q-networks' MSE losses against the shared Bellman target.

        Args:
            obs, act, rew, next_obs, done: a transition batch, shapes
                (B, obs_dim), (B, act_dim), (B,), (B, obs_dim), (B,).

        Returns:
            torch.Tensor: scalar critic loss.
        """
        with torch.no_grad():
            target_q = self.compute_target_q(next_obs, rew, done)

        q1_pred, q2_pred = self.critic(obs, act)
        critic_loss = 0.5 * (
            F.mse_loss(q1_pred, target_q) + F.mse_loss(q2_pred, target_q)
        )
        return critic_loss

    # ---- core piece 5: actor loss -------------------------------------------
    def compute_actor_loss(self, obs: torch.Tensor):
        """
        SAC actor objective:
            J_pi = E[ alpha * log pi(a|s) - min(Q1(s, a), Q2(s, a)) ]

        Actions are freshly sampled from the current policy (reparameterized),
        and gradients flow through the critics into the actor.

        Args:
            obs (torch.Tensor): shape (B, obs_dim).

        Returns:
            actor_loss (torch.Tensor): scalar.
            logp_new (torch.Tensor): shape (B,), log-probs of the freshly
                sampled actions (reused by compute_alpha_loss).
        """
        act_new, logp_new = self.actor.sample(obs)
        q1_new, q2_new = self.critic(obs, act_new)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha * logp_new - q_new).mean()
        return actor_loss, logp_new

    # ---- core piece 6: temperature (alpha) loss ------------------------------
    def compute_alpha_loss(self, logp_new: torch.Tensor) -> torch.Tensor:
        """
        SAC temperature objective:
            J_alpha = E[ -log_alpha * (log pi(a|s) + target_entropy) ]

        `logp_new + target_entropy` is detached so this loss only updates
        `log_alpha`, never the actor.

        Args:
            logp_new (torch.Tensor): shape (B,), log-probs from the current policy.

        Returns:
            torch.Tensor: scalar alpha loss.
        """
        alpha_loss = -(
            self.log_alpha * (logp_new + self.target_entropy).detach()
        ).mean()
        return alpha_loss

    # ---- core piece 7: soft target update -----------------------------------
    def soft_update_targets(self) -> None:
        """Polyak-average the target critics toward the online critics."""
        polyak_update(self.critic_target, self.critic, self.tau)

    # ---- one full SAC update step -------------------------------------------
    def update(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
    ) -> dict:
        """
        One SAC update step: critic -> actor -> alpha -> soft target update.

        Returns:
            dict: {"actor_loss", "critic_loss", "alpha_loss", "alpha"} as floats.
        """
        critic_loss = self.compute_critic_loss(obs, act, rew, next_obs, done)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss, logp_new = self.compute_actor_loss(obs)
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = self.compute_alpha_loss(logp_new)
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        self.soft_update_targets()

        return {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item(),
        }
