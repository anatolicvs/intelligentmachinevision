"""Trains and evaluates the agents of ``reinforcement_learning/`` on the Lime environments.

The agents (PPO, SAC, DQN) come from ``reinforcement_learning/exercises/``, the buffers from there and from
``reinforcement_learning/rl/``. This module holds only the training loops and the evaluation.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from . import constants as C

if str(C.RL_DIR) not in sys.path:
    sys.path.insert(0, str(C.RL_DIR))

from exercises.ex2_dqn import DQN, ReplayBuffer as DQNReplayBuffer  # noqa: E402
from exercises.ex3_ppo import PPOAgent  # noqa: E402
from exercises.ex4_sac import SACAgent  # noqa: E402
from rl.buffers import ReplayBuffer, RolloutBuffer  # noqa: E402
from rl.common import set_seed  # noqa: E402


def select_torch_device(prefer_cuda: bool = True) -> torch.device:
    """The GPU if a small tensor operation works on it, else the CPU.

    A visible GPU can be too old for the installed PyTorch.
    """
    if prefer_cuda and torch.cuda.is_available():
        try:
            torch.ones(4, device="cuda").sum().item()
            return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")


@dataclass
class TrainHistory:
    steps: List[int] = field(default_factory=list)
    eval_returns: List[float] = field(default_factory=list)
    eval_success_rates: List[float] = field(default_factory=list)
    eval_metric: List[float] = field(default_factory=list)


def evaluate_policy(env, agent, algo: str = "ppo", num_episodes: int = 10, seed_base: int = 1000) -> Dict[str, float]:
    """Means over ``num_episodes`` episodes with the deterministic action of the agent.

    ``LimeArmReachEnv`` reports no ``success``, so its success rate is always 0.
    """
    returns, lengths, successes, final_dists, pose_errs = [], [], [], [], []
    if hasattr(agent, "eval_mode"):
        agent.eval_mode()
    with torch.inference_mode():
        for ep in range(num_episodes):
            obs, _ = env.reset(seed=seed_base + ep)
            done = False
            ep_ret, ep_len = 0.0, 0
            last_info = {}
            while not done:
                if algo == "dqn":
                    action = agent.predict_action(obs)
                else:
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
                    action = agent.predict_action(obs_t).cpu().numpy().squeeze(0)
                obs, reward, term, trunc, info = env.step(action)
                ep_ret += float(reward)
                ep_len += 1
                done = term or trunc
                last_info = info
            returns.append(ep_ret)
            lengths.append(ep_len)
            successes.append(float(last_info.get("success", False)))
            if "dist_to_goal" in last_info:
                final_dists.append(float(last_info["dist_to_goal"]))
            elif "ee_tracking_error" in last_info:
                final_dists.append(float(last_info["ee_tracking_error"]))
            if "pose_est_error" in last_info:
                pose_errs.append(float(last_info["pose_est_error"]))

    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": float(np.mean(successes)),
        "mean_final_error": float(np.mean(final_dists)) if final_dists else 0.0,
        "mean_pose_est_error": float(np.mean(pose_errs)) if pose_errs else 0.0,
    }


def train_ppo(
    env,
    eval_env,
    total_iterations: int = 25,
    n_steps: int = 512,
    mini_batch_size: int = 128,
    n_epochs: int = 8,
    hidden_sizes=(128, 128),
    learning_rate: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    seed: int = 42,
    device: Optional[torch.device] = None,
    save_path: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    verbose: bool = True,
) -> tuple[PPOAgent, TrainHistory]:
    """Train ``PPOAgent`` of ``reinforcement_learning/exercises/ex3_ppo.py`` on ``env``."""
    set_seed(seed)
    device = device or select_torch_device()
    agent = PPOAgent(
        obs_dim=env.state_dim,
        act_dim=env.action_dim,
        hidden_sizes=list(hidden_sizes),
        n_steps=n_steps,
        mini_batch_size=mini_batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        value_loss_coeff=0.25,
        entropy_coeff=0.01,
        clip_ratio=0.2,
        learning_rate=learning_rate,
        target_kl=0.02,
        max_grad_norm=0.5,
        device=device,
    )
    buffer = RolloutBuffer(
        obs_dim=env.state_dim,
        act_dim=env.action_dim,
        size=n_steps,
        gamma=gamma,
        gae_lambda=gae_lambda,
        device=device,
    )

    writer = None
    if log_dir is not None:
        from torch.utils.tensorboard import SummaryWriter

        Path(log_dir).mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(log_dir))

    history = TrainHistory()
    obs, _ = env.reset(seed=seed)
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    done = False

    for it in range(1, total_iterations + 1):
        agent.train_mode()
        with torch.inference_mode():
            for _ in range(n_steps):
                if done:
                    obs, _ = env.reset()
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                act_raw, act_clip, val, logp, mu, std = agent.select_action(obs_t)
                next_obs, rew, term, trunc, _info = env.step(act_clip.cpu().numpy().squeeze(0))
                next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=device).unsqueeze(0)
                done = term or trunc
                if trunc and not term:
                    rew = float(rew) + gamma * agent.critic(next_obs_t).item()
                buffer.store(
                    obs=obs_t,
                    act=act_raw,
                    rew=float(rew),
                    done=done,
                    val=val,
                    logp=logp,
                    mu=mu,
                    std=std,
                )
                obs_t = next_obs_t

            last_val = 0.0 if done else agent.critic(obs_t).item()
            buffer.compute_returns(last_val)
            batch = buffer.get(device=device)

        stats = agent.update(batch)
        metrics = evaluate_policy(eval_env, agent, algo="ppo", num_episodes=5)
        step = it * n_steps
        history.steps.append(step)
        history.eval_returns.append(metrics["mean_return"])
        history.eval_success_rates.append(metrics["success_rate"])
        history.eval_metric.append(metrics["mean_final_error"])

        if writer is not None:
            writer.add_scalar("train/kl", float(stats.mean_kl), step)
            writer.add_scalar("train/surrogate_loss", stats.mean_surrogate_loss, step)
            writer.add_scalar("train/value_loss", stats.mean_value_loss, step)
            writer.add_scalar("eval/return", metrics["mean_return"], step)
            writer.add_scalar("eval/success_rate", metrics["success_rate"], step)
            writer.add_scalar("eval/final_error", metrics["mean_final_error"], step)

        if verbose and (it == 1 or it % max(1, total_iterations // 5) == 0 or it == total_iterations):
            print(
                f"[PPO] iter {it:3d}/{total_iterations}  steps={step:6d}  "
                f"ret={metrics['mean_return']:6.2f}  succ={metrics['success_rate']:.2f}  "
                f"err={metrics['mean_final_error']:.3f}  kl={float(stats.mean_kl):.4f}",
                flush=True,
            )

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        agent.save(save_path)
    if writer is not None:
        writer.close()
    return agent, history


def train_sac(
    env,
    eval_env,
    total_steps: int = 4000,
    learning_start_steps: int = 300,
    batch_size: int = 128,
    train_freq: int = 100,
    gradient_steps: int = 40,
    hidden_sizes=(128, 128),
    seed: int = 42,
    device: Optional[torch.device] = None,
    save_path: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    verbose: bool = True,
) -> tuple[SACAgent, TrainHistory]:
    """Train ``SACAgent`` of ``reinforcement_learning/exercises/ex4_sac.py`` on ``env``."""
    set_seed(seed)
    device = device or select_torch_device()
    agent = SACAgent(
        obs_dim=env.state_dim,
        act_dim=env.action_dim,
        hidden_sizes=list(hidden_sizes),
        actor_lr=3e-4,
        critic_lr=3e-4,
        alpha_lr=3e-4,
        gamma=0.99,
        tau=0.005,
        init_alpha=0.2,
        target_entropy=None,
        device=device,
    )
    replay = ReplayBuffer(env.state_dim, env.action_dim, max_size=max(20_000, total_steps), device=device)

    writer = None
    if log_dir is not None:
        from torch.utils.tensorboard import SummaryWriter

        Path(log_dir).mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(log_dir))

    history = TrainHistory()
    obs, _ = env.reset(seed=seed)
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    eval_interval = max(train_freq, total_steps // 6)

    for step in range(1, total_steps + 1):
        agent.train_mode()
        with torch.no_grad():
            if step < learning_start_steps:
                act_t = torch.empty((1, env.action_dim), device=device).uniform_(-1.0, 1.0)
            else:
                act_t = agent.sample_action(obs_t)
        next_obs, rew, term, trunc, _info = env.step(act_t.cpu().numpy().squeeze(0))
        next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=device).unsqueeze(0)
        done = term or trunc
        replay.store(obs_t.squeeze(0), act_t.squeeze(0), float(rew), next_obs_t.squeeze(0), bool(term))
        obs_t = next_obs_t
        if done:
            obs, _ = env.reset()
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

        if step >= learning_start_steps and step % train_freq == 0 and replay.size >= batch_size:
            for _ in range(gradient_steps):
                stats = agent.update(replay.sample_batch(batch_size))
            if writer is not None:
                writer.add_scalar("train/critic_loss", stats.critic_loss, step)
                writer.add_scalar("train/actor_loss", stats.actor_loss, step)
                writer.add_scalar("train/alpha", stats.alpha, step)

        if step % eval_interval == 0 or step == total_steps:
            metrics = evaluate_policy(eval_env, agent, algo="sac", num_episodes=5)
            history.steps.append(step)
            history.eval_returns.append(metrics["mean_return"])
            history.eval_success_rates.append(metrics["success_rate"])
            history.eval_metric.append(metrics["mean_final_error"])
            if writer is not None:
                writer.add_scalar("eval/return", metrics["mean_return"], step)
                writer.add_scalar("eval/success_rate", metrics["success_rate"], step)
            if verbose:
                print(
                    f"[SAC] step {step:6d}/{total_steps}  "
                    f"ret={metrics['mean_return']:6.2f}  succ={metrics['success_rate']:.2f}  "
                    f"err={metrics['mean_final_error']:.3f}",
                    flush=True,
                )

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        agent.save(save_path)
    if writer is not None:
        writer.close()
    return agent, history


def train_dqn(
    env,
    eval_env,
    num_episodes: int = 40,
    hidden_dim: int = 128,
    batch_size: int = 64,
    seed: int = 42,
    device: Optional[torch.device] = None,
    save_path: Optional[Path] = None,
    verbose: bool = True,
) -> tuple[DQN, TrainHistory]:
    """Train ``DQN`` of ``reinforcement_learning/exercises/ex2_dqn.py`` on ``LimeNavEnv`` with discrete actions."""
    set_seed(seed)
    device = device or select_torch_device()
    agent = DQN(
        state_dim=env.state_dim,
        hidden_dim=hidden_dim,
        action_dim=env.action_dim,
        learning_rate=1e-3,
        gamma=0.99,
        epsilon=0.25,
        target_update=20,
        device=device,
    )
    replay = DQNReplayBuffer(capacity=20_000)
    history = TrainHistory()
    total_steps = 0

    for ep in range(1, num_episodes + 1):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        agent.epsilon = max(0.05, 0.35 * (1.0 - ep / max(1, num_episodes)))
        while not done:
            action = agent.take_action(obs)
            next_obs, rew, term, trunc, _info = env.step(action)
            done = term or trunc
            replay.add(obs, action, float(rew), next_obs, float(term))
            obs = next_obs
            total_steps += 1
            if replay.size() >= batch_size:
                b_s, b_a, b_r, b_ns, b_d = replay.sample(batch_size)
                agent.update({"states": b_s, "actions": b_a, "rewards": b_r, "next_states": b_ns, "dones": b_d})

        if ep % max(1, num_episodes // 5) == 0 or ep == num_episodes:
            metrics = evaluate_policy(eval_env, agent, algo="dqn", num_episodes=5)
            history.steps.append(total_steps)
            history.eval_returns.append(metrics["mean_return"])
            history.eval_success_rates.append(metrics["success_rate"])
            history.eval_metric.append(metrics["mean_final_error"])
            if verbose:
                print(
                    f"[DQN] ep {ep:3d}/{num_episodes}  steps={total_steps:6d}  "
                    f"ret={metrics['mean_return']:6.2f}  succ={metrics['success_rate']:.2f}  "
                    f"err={metrics['mean_final_error']:.3f}",
                    flush=True,
                )

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        agent.save(save_path)
    return agent, history
