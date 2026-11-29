"""Thunks: one function per algorithm. One call trains one run.

Spinning Up rule: an algorithm is a plain function, and every hyperparameter is
a keyword argument. Thus a command-line flag --clip_ratio 0.1 becomes the call
ppo(clip_ratio=0.1). The learners come from the exercises:
- dqn: DQN and ReplayBuffer of exercises/ex2_dqn.py, defaults from ex2_dqn_config.py.
- ppo: PPOAgent of exercises/ex3_ppo.py, defaults from ex3_ppo_config.py, and the
  rollout loop of scripts/train_ppo.py.
Each thunk writes progress.txt (one row per epoch) and pyt_save/model.pt.
"""

import time
from itertools import chain
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from exercises.ex2_dqn import DQN, ReplayBuffer
from exercises.ex2_dqn_config import DQN_PARAMETERS as DQN_CFG
from algorithms.ppo_kl_stop import PPOKLStopAgent
from exercises.ex3_ppo import PPOAgent
from exercises.ex3_ppo_config import PPO_PARAMETERS as PPO_CFG
from rl.buffers import RolloutBuffer
from rl.common import set_seed
from rl.networks import build_mlp
from scripts.train_ppo import evaluate_policy

from .logx import ProgressLogger
from .run_utils import setup_logger_kwargs
from .user_config import RL_DIR

# The SO-100 task as a Gymnasium id, thus --env SO100Reach-v0 works like CartPole-v1.
SO100_ENV_ID = "SO100Reach-v0"
if SO100_ENV_ID not in gym.registry:
    gym.register(
        id=SO100_ENV_ID,
        entry_point="envs.so100_rl_env:SO100RLEnv",
        kwargs={"xml_path": str(RL_DIR / "assets" / "mujoco" / "so100_pos_ctrl.xml")},
        disable_env_checker=True,
    )


def _stats(values, prefix):
    if not values:
        nan = float("nan")
        return {f"Average{prefix}": nan, f"Std{prefix}": nan, f"Max{prefix}": nan, f"Min{prefix}": nan}
    a = np.asarray(values, dtype=np.float64)
    return {f"Average{prefix}": a.mean(), f"Std{prefix}": a.std(),
            f"Max{prefix}": a.max(), f"Min{prefix}": a.min()}


def _logger(logger_kwargs, algo, seed):
    kw = logger_kwargs or setup_logger_kwargs(algo, seed)
    return ProgressLogger(kw["output_dir"], kw.get("exp_name")), kw["output_dir"]


# ------------------------------------------------------------------ PPO

# Agent classes that share the PPO rollout loop below. To develop a variant: subclass PPOAgent in
# algorithms/, add it here, then run a grid with --agent ppo YOUR_NAME (README.md, "Develop").
PPO_AGENTS = {"ppo": PPOAgent, "ppo_kl_stop": PPOKLStopAgent}


def ppo(env_fn=None, ac_kwargs=None, seed=0,
        total_iterations=PPO_CFG["total_iterations"], n_steps=PPO_CFG["n_steps"],
        mini_batch_size=PPO_CFG["mini_batch_size"], n_epochs=PPO_CFG["n_epochs"],
        gamma=PPO_CFG["gamma"], gae_lambda=PPO_CFG["gae_lambda"],
        surrogate_loss_coeff=PPO_CFG["surrogate_loss_coeff"],
        value_loss_coeff=PPO_CFG["value_loss_coeff"], entropy_coeff=PPO_CFG["entropy_coeff"],
        clip_ratio=PPO_CFG["clip_ratio"], learning_rate=PPO_CFG["learning_rate"],
        target_kl=PPO_CFG["target_kl"], max_grad_norm=PPO_CFG["max_grad_norm"],
        num_test_episodes=5, device="cpu", agent="ppo", logger_kwargs=None):
    """PPO (exercise 3) on the SO-100 end-effector reach task.

    agent        name of the agent class in PPO_AGENTS: "ppo" (exercise 3) or a variant from algorithms/,
                 for example "ppo_kl_stop". Give several names to compare variants in one grid.
    env_fn       builds the environment. Default: gymnasium.make("SO100Reach-v0").
    ac_kwargs    dict(hidden_sizes=[...], activation=torch.nn.ReLU) for actor and critic.
    seed         seeds Python, NumPy and torch (rl.common.set_seed).
    total_iterations, n_steps
                 one iteration = one epoch = n_steps environment steps, then one update.
    clip_ratio   PPO epsilon. This agent clips the value loss with it too.
    learning_rate, target_kl
                 start value of the adaptive learning rate, and its KL target.
    num_test_episodes
                 deterministic evaluation episodes after each update.
    The other names are the keys of exercises/ex3_ppo_config.py.
    """
    ac_kwargs = dict(ac_kwargs or {})
    hidden_sizes = list(ac_kwargs.get("hidden_sizes", PPO_CFG["hidden_sizes"]))
    activation = ac_kwargs.get("activation", nn.ReLU)
    env_fn = env_fn or (lambda: gym.make(SO100_ENV_ID))

    set_seed(seed)
    device = torch.device(device)
    env, test_env = env_fn(), env_fn()
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    if agent not in PPO_AGENTS:
        raise ValueError(f"unknown agent {agent!r}. Choose one of: {', '.join(sorted(PPO_AGENTS))}.")
    agent = PPO_AGENTS[agent](
        obs_dim=obs_dim, act_dim=act_dim, hidden_sizes=hidden_sizes, n_steps=n_steps,
        mini_batch_size=mini_batch_size, n_epochs=n_epochs, gamma=gamma, gae_lambda=gae_lambda,
        surrogate_loss_coeff=surrogate_loss_coeff, value_loss_coeff=value_loss_coeff,
        entropy_coeff=entropy_coeff, clip_ratio=clip_ratio, learning_rate=learning_rate,
        target_kl=target_kl, max_grad_norm=max_grad_norm, device=device,
    )
    if activation is not nn.ReLU:  # rl.networks builds ReLU nets; rebuild for --act
        agent.actor.mu_net = build_mlp(obs_dim, hidden_sizes, act_dim, activation).to(device)
        agent.critic.net = build_mlp(obs_dim, hidden_sizes, 1, activation).to(device)
        agent.optimizer = torch.optim.Adam(
            chain(agent.actor.parameters(), agent.critic.parameters()), lr=learning_rate)
    buffer = RolloutBuffer(obs_dim=obs_dim, act_dim=act_dim, size=n_steps,
                           gamma=gamma, gae_lambda=gae_lambda, device=device)
    logger, output_dir = _logger(logger_kwargs, "ppo", seed)

    def as_tensor(o):
        return torch.as_tensor(o, dtype=torch.float, device=device).unsqueeze(0)

    obs, _ = env.reset(seed=seed)
    test_env.reset(seed=seed + 1)
    obs = as_tensor(obs)
    ep_ret, ep_len, start = 0.0, 0, time.time()
    for it in range(1, total_iterations + 1):
        agent.train_mode()
        ep_rets, ep_lens = [], []
        with torch.inference_mode():
            for _ in range(n_steps):
                act_raw, act_env, value, logp, mu, std = agent.select_action(obs)
                next_obs, rew, terminated, truncated, _ = env.step(act_env.cpu().numpy().squeeze(0))
                ep_ret, ep_len = ep_ret + rew, ep_len + 1
                next_obs = as_tensor(next_obs)
                if truncated and not terminated:  # time-out: bootstrap, as train_ppo.py
                    rew += gamma * agent.critic(next_obs).item()
                done = terminated or truncated
                buffer.store(obs=obs, act=act_raw, rew=rew, done=done, val=value,
                             logp=logp, mu=mu, std=std)
                obs = next_obs
                if done:
                    ep_rets.append(ep_ret)
                    ep_lens.append(ep_len)
                    ep_ret, ep_len = 0.0, 0
                    obs = as_tensor(env.reset()[0])
            buffer.compute_returns(agent.critic(obs).item())
            batch = buffer.get(device=device)

        stats = agent.update(batch)
        test_ret, _, test_err = evaluate_policy(test_env, agent, num_episodes=num_test_episodes)
        logger.log(
            Epoch=it, TotalEnvInteracts=it * n_steps, **_stats(ep_rets, "EpRet"),
            EpLen=float(np.mean(ep_lens)) if ep_lens else float("nan"),
            AverageTestEpRet=test_ret, TestEETrackingError=test_err,
            KL=float(stats.mean_kl), LossPi=stats.mean_surrogate_loss,
            LossV=stats.mean_value_loss, Entropy=stats.mean_entropy,
            LR=agent.learning_rate, ActStd=agent.actor.action_std.mean().item(),
            Updates=float(getattr(agent, "num_minibatch_updates", n_epochs * -(-n_steps // mini_batch_size))),
            Time=time.time() - start,
        )

    _save(agent, output_dir)
    env.close()
    test_env.close()
    logger.close()


# ------------------------------------------------------------------ DQN


def dqn(env_fn=None, ac_kwargs=None, seed=0, steps_per_epoch=1000, epochs=50,
        lr=DQN_CFG["lr"], epsilon=DQN_CFG["epsilon"], target_update=DQN_CFG["target_update"],
        gamma=DQN_CFG["gamma"], buffer_size=DQN_CFG["buffer_size"],
        minimal_size=DQN_CFG["minimal_size"], batch_size=DQN_CFG["batch_size"],
        num_test_episodes=5, device="cpu", logger_kwargs=None):
    """DQN (exercise 2) on a discrete-action Gymnasium task.

    env_fn       builds the environment. Default: gymnasium.make("CartPole-v1").
    ac_kwargs    dict(hidden_sizes=[...], activation=torch.nn.ReLU) for the Q-network.
    steps_per_epoch, epochs
                 one epoch = steps_per_epoch environment steps, then one progress row.
    num_test_episodes
                 greedy evaluation episodes after each epoch.
    The other names are the keys of exercises/ex2_dqn_config.py.
    """
    ac_kwargs = dict(ac_kwargs or {})
    hidden_sizes = list(ac_kwargs.get("hidden_sizes", [DQN_CFG["hidden_dim"]]))
    activation = ac_kwargs.get("activation", nn.ReLU)
    env_fn = env_fn or (lambda: gym.make("CartPole-v1"))

    set_seed(seed)
    device = torch.device(device)
    env, test_env = env_fn(), env_fn()
    env.action_space.seed(seed)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n

    agent = DQN(state_dim=obs_dim, hidden_dim=hidden_sizes[0], action_dim=n_actions,
                learning_rate=lr, gamma=gamma, epsilon=epsilon,
                target_update=target_update, device=device)
    # Swap the one-layer QNet for an MLP, thus --hid and --act work.
    # take_action() and update() stay the exercise code.
    agent.q_net = build_mlp(obs_dim, hidden_sizes, n_actions, activation).to(device)
    agent.target_q_net = build_mlp(obs_dim, hidden_sizes, n_actions, activation).to(device)
    agent.target_q_net.load_state_dict(agent.q_net.state_dict())
    agent.optimizer = torch.optim.Adam(agent.q_net.parameters(), lr=lr)
    replay = ReplayBuffer(buffer_size)
    logger, output_dir = _logger(logger_kwargs, "dqn", seed)

    obs, _ = env.reset(seed=seed)
    test_env.reset(seed=seed + 1)
    ep_ret, start = 0.0, time.time()
    for epoch in range(1, epochs + 1):
        ep_rets = []
        for _ in range(steps_per_epoch):
            action = agent.take_action(obs)
            next_obs, rew, terminated, truncated, _ = env.step(action)
            # Store `terminated`, not `truncated`: a time-out is no terminal state.
            replay.add(obs, action, rew, next_obs, terminated)
            obs, ep_ret = next_obs, ep_ret + rew
            if replay.size() > minimal_size:
                s, a, r, ns, d = replay.sample(batch_size)
                agent.update(dict(states=s, actions=a, rewards=r, next_states=ns, dones=d))
            if terminated or truncated:
                ep_rets.append(ep_ret)
                ep_ret = 0.0
                obs, _ = env.reset()

        test_rets = []
        for _ in range(num_test_episodes):
            o, _ = test_env.reset()
            done, ret = False, 0.0
            while not done:
                o, r, term, trunc, _ = test_env.step(agent.predict_action(o))
                ret, done = ret + r, term or trunc
            test_rets.append(ret)
        logger.log(Epoch=epoch, TotalEnvInteracts=epoch * steps_per_epoch,
                   **_stats(ep_rets, "EpRet"), **_stats(test_rets, "TestEpRet"),
                   Time=time.time() - start)

    _save(agent, output_dir)
    env.close()
    test_env.close()
    logger.close()


def _save(agent, output_dir):
    """Write OUTPUT_DIR/pyt_save/model.pt, the Spinning Up place for a PyTorch agent."""
    save_dir = Path(output_dir) / "pyt_save"
    save_dir.mkdir(parents=True, exist_ok=True)
    agent.save(save_dir / "model.pt")


ALGOS = {"dqn": dqn, "ppo": ppo}
