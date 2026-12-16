import argparse
import atexit
import json
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch
import tqdm

import configs
from agents import agents
from infrastructure import utils
from infrastructure import pytorch_util as ptu
from infrastructure.log_utils import setup_wandb, Logger, dump_log, remove_functions
from infrastructure.replay_buffer import ReplayBuffer
from infrastructure.csv_rows import float_rows
from infrastructure.run_lock import EXIT_LOCKED, RunLock, RunLocked
from infrastructure.chunk_buffer import OfflineChunkSampler, OnlineChunkBuffer
from infrastructure.cuda_graph import GraphedUpdate
from infrastructure.determinism import use_builtin_kernels
from infrastructure.tb_log import attach_grad_norms, gpu_memory, learning_rates, make_writer


# ---------------------------------------------------------------------------------------------------------------------
# Helpers (lesson additions). The upstream TODOs are solved in run_offline_training_loop, run_online_training_loop and
# main below.
# ---------------------------------------------------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_agent(config: dict, dataset) -> torch.nn.Module:
    example_batch = dataset.sample(1)
    agent_cls = agents[config["agent"]]
    return agent_cls(
        example_batch['observations'].shape[1:],
        example_batch['actions'].shape[-1],
        **config["agent_kwargs"],
    )


def make_eval_env(config: dict, seed: int):
    """A second environment for evaluation only, so that evaluation never disturbs the data-collection episode."""
    import ogbench
    env = ogbench.make_env_and_datasets(config["env_name"], env_only=True)
    env = utils.EpisodeMonitor(env, filter_regexes=['.*privileged.*', '.*proprio.*'])
    env.reset(seed=seed)  # fixes the stream of start states of all later resets
    return env


class TensorDataset:
    """The offline dataset as torch tensors on the training device: one batch costs one index draw, no copy."""

    def __init__(self, dataset):
        n = len(dataset)
        self.size = n
        self.data = {
            "observations": torch.as_tensor(np.asarray(dataset.observations[:n]), dtype=torch.float32, device=ptu.device),
            "actions": torch.as_tensor(np.asarray(dataset.actions[:n]), dtype=torch.float32, device=ptu.device),
            "rewards": torch.as_tensor(np.asarray(dataset.rewards[:n]), dtype=torch.float32, device=ptu.device),
            "next_observations": torch.as_tensor(np.asarray(dataset.next_observations[:n]), dtype=torch.float32, device=ptu.device),
            "dones": torch.as_tensor(np.asarray(dataset.dones[:n]), dtype=torch.float32, device=ptu.device),
        }

    def sample(self, batch_size: int) -> dict:
        idx = torch.randint(0, self.size, (batch_size,), device=ptu.device)
        return {k: v[idx] for k, v in self.data.items()}


def to_torch_batch(batch: dict) -> dict:
    return {k: ptu.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in batch.items()}


def concat_batches(a: dict, b: dict) -> dict:
    return {k: torch.cat([a[k], b[k]], dim=0) for k in a}


def make_updater(agent, args):
    """agent.update as one CUDA graph (infrastructure/cuda_graph.py) on a GPU, else the plain call."""
    if getattr(args, "cuda_graph", 0) and ptu.device.type == "cuda":
        return GraphedUpdate(agent)
    return lambda batch, step: agent_update(agent, batch, step)


def agent_update(agent, batch: dict, step: int) -> dict:
    return agent.update(
        batch["observations"],
        batch["actions"],
        batch["rewards"],
        batch["next_observations"],
        batch["dones"],
        step,
    )


def metrics_to_floats(metrics: dict) -> dict:
    """The agents return detached tensors (no GPU sync in each step); convert them only when a row is logged."""
    return {k: float(v) for k, v in metrics.items()}


def evaluate(agent, env, num_trajectories: int) -> dict:
    ep_len = env.spec.max_episode_steps or env.max_episode_steps
    with torch.no_grad():
        trajectories = utils.sample_n_trajectories(env, agent, num_trajectories, ep_len)
    successes = [float(t["episode_statistics"]["s"]) for t in trajectories]
    lengths = [float(t["episode_statistics"]["l"]) for t in trajectories]
    return {
        "eval/success_rate": float(np.mean(successes)),
        "eval/num_trajectories": len(successes),
        "eval/mean_length": float(np.mean(lengths)),
    }


def exploration_action(agent, observation):
    """Online data collection: a stochastic action. SAC+BC and DSRL evaluate with a deterministic action, so they
    provide `get_exploration_action`; the flow agents already sample in `get_action`."""
    fn = getattr(agent, "get_exploration_action", None)
    if fn is not None:
        return fn(observation)
    return agent.get_action(observation)


def copy_offline_rows(src_dir: str, train_logger: Logger, eval_logger: Logger, last_step: int) -> None:
    """Start an online run from a saved offline phase: copy its offline rows so that the curves stay complete."""
    for name, logger in (("train.csv", train_logger), ("eval.csv", eval_logger)):
        for row in float_rows(os.path.join(src_dir, name)):  # the source run can still write its online rows
            step = int(row.pop("step"))
            if step > last_step:
                continue
            logger.log(row, step=step)


# ---------------------------------------------------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------------------------------------------------

def run_offline_training_loop(config: dict, train_logger, eval_logger, args: argparse.Namespace, start_step: int = 0):
    """
    Run offline training loop
    """
    seed_everything(args.seed)
    ptu.init_gpu(use_gpu=not args.no_gpu, gpu_id=args.which_gpu)

    _, dataset = config["make_env_and_dataset"]()
    eval_env = make_eval_env(config, seed=args.seed + 10_000)
    agent = make_agent(config, dataset)
    if config.get("chunk_length"):
        data = OfflineChunkSampler(dataset, config["chunk_length"], config["discount"], ptu.device)
    else:
        data = TensorDataset(dataset)

    grad_norms = attach_grad_norms(agent)
    update = make_updater(agent, args)
    t0 = t_last = time.time()
    for step in tqdm.trange(1, config["offline_training_steps"] + 1, dynamic_ncols=True, disable=args.no_tqdm):
        batch = data.sample(config["batch_size"])
        metrics = update(batch, step)

        if step % args.log_interval == 0:
            row = metrics_to_floats({**metrics, **grad_norms})  # the only GPU sync of a step: once per log interval
            now = time.time()
            row["time/elapsed_s"] = now - t0
            row["time/updates_per_s"] = args.log_interval / (now - t_last)
            t_last = now
            row.update(learning_rates(agent))
            row.update(gpu_memory())
            train_logger.log(row, step=start_step + step)

        if step % args.eval_interval == 0 or step == config["offline_training_steps"]:
            eval_logger.log(evaluate(agent, eval_env, args.num_eval_trajectories), step=start_step + step)

    agent_path = os.path.join(args.save_dir, "agent_offline.pt")
    torch.save(agent.state_dict(), agent_path)
    return agent_path


def run_online_training_loop(config: dict, train_logger, eval_logger, args: argparse.Namespace, agent_path: str, start_step: int = 0):
    """
    Run online training loop
    """
    seed_everything(args.seed + 1)
    ptu.init_gpu(use_gpu=not args.no_gpu, gpu_id=args.which_gpu)

    env, dataset = config["make_env_and_dataset"]()
    env.reset(seed=args.seed + 20_000)
    eval_env = make_eval_env(config, seed=args.seed + 30_000)

    # Carry the offline agent over: same networks and weights, fresh optimizer states.
    agent = make_agent(config, dataset)
    if agent_path is not None:
        agent.load_state_dict(torch.load(agent_path, map_location=ptu.device))

    if hasattr(agent, "on_online_start"):
        agent.on_online_start()
    grad_norms = attach_grad_norms(agent)
    update = make_updater(agent, args)  # after on_online_start: the graph records the online alpha

    online_steps = config["online_training_steps"]
    num_offline = int(config.get("offline_data", 0))
    capacity = max(config["replay_buffer_capacity"], num_offline + online_steps + 1)
    chunk_length = config.get("chunk_length")
    if chunk_length:
        # Own method: the buffer keeps episode ends and returns chunks of h steps inside one episode.
        assert num_offline == 0, "--offline_data is not used with chunked agents; use --offline_ratio"
        replay_buffer = OnlineChunkBuffer(online_steps + 1, chunk_length, config["discount"])
    else:
        replay_buffer = ReplayBuffer(capacity=capacity)

    # Section 4.1: retain offline data. Copy `num_offline` random offline transitions into the online replay buffer.
    if num_offline > 0:
        idx = np.random.choice(len(dataset), size=min(num_offline, len(dataset)), replace=False)
        replay_buffer.insert_batch(
            observations=dataset.observations[idx],
            actions=dataset.actions[idx],
            rewards=dataset.rewards[idx],
            next_observations=dataset.next_observations[idx],
            dones=dataset.dones[idx],
        )

    # Symmetric sampling (RLPD style, used by the own method of Part III): a fixed share of each batch from the
    # offline dataset, the rest from the online replay buffer.
    offline_ratio = float(config.get("offline_ratio", 0.0))
    offline_data = None
    if offline_ratio > 0:
        if chunk_length:
            offline_data = OfflineChunkSampler(dataset, chunk_length, config["discount"], ptu.device)
        else:
            offline_data = TensorDataset(dataset)
    batch_size = config["batch_size"]
    n_off = int(round(offline_ratio * batch_size))

    wsrl_steps = int(config.get("wsrl_steps", 0))
    utd = int(config.get("utd", 1))
    online_eval_interval = int(config.get("online_eval_interval", args.eval_interval))

    def reset_policy():
        if hasattr(agent, "reset"):
            agent.reset()

    def sample_online(n):
        if chunk_length:
            return replay_buffer.sample(n, ptu.device)
        return to_torch_batch(replay_buffer.sample(n))

    online_logger = Logger(os.path.join(args.save_dir, "online.csv"), getattr(args, "writer", None), "online")
    observation, _ = env.reset()
    reset_policy()
    episode_return, episode_length, episodes = 0.0, 0, 0
    recent_success = []
    t0 = t_last = time.time()
    update_count = updates_last = 0
    # A finer log in the online phase shows the change of losses and Q-values right after the switch (Part I, Q1).
    online_log_interval = getattr(args, "online_log_interval", None) or args.log_interval

    for step in tqdm.trange(1, online_steps + 1, dynamic_ncols=True, disable=args.no_tqdm):
        # 1. Act in the environment with the current policy.
        with torch.no_grad():
            action = exploration_action(agent, observation)
        next_observation, reward, terminated, truncated, info = env.step(action)
        # Bootstrap through time-limit truncation; stop only at a true terminal state (task solved).
        transition = dict(
            observation=np.asarray(observation, dtype=np.float32),
            action=np.asarray(action, dtype=np.float32),
            reward=float(reward),
            next_observation=np.asarray(next_observation, dtype=np.float32),
            done=bool(terminated),
        )
        if chunk_length:
            replay_buffer.insert(**transition, episode_end=bool(terminated or truncated))
        else:
            replay_buffer.insert(**transition)
        episode_return += float(reward)
        episode_length += 1
        if terminated or truncated:
            episodes += 1
            recent_success.append(float(info.get("success", 0.0)))
            online_logger.log(
                {
                    "online/episode_success": float(info.get("success", 0.0)),
                    "online/episode_return": episode_return,
                    "online/episode_length": episode_length,
                    "online/episodes": episodes,
                },
                step=start_step + step,
            )
            observation, _ = env.reset()
            reset_policy()
            episode_return, episode_length = 0.0, 0
        else:
            observation = next_observation

        # 2. Update the agent. Section 4.2 (WSRL): no update during the first `wsrl_steps` steps.
        metrics = None
        if step > wsrl_steps and len(replay_buffer) >= batch_size:
            for _ in range(utd):
                if offline_data is not None:
                    batch = concat_batches(offline_data.sample(n_off), sample_online(batch_size - n_off))
                else:
                    batch = sample_online(batch_size)
                metrics = update(batch, start_step + step)
                update_count += 1

        if step % online_log_interval == 0:
            row = metrics_to_floats({**metrics, **grad_norms}) if metrics is not None else {}
            now = time.time()
            row["time/elapsed_s"] = now - t0
            row["time/env_steps_per_s"] = online_log_interval / (now - t_last)
            row["time/updates_per_s"] = (update_count - updates_last) / (now - t_last)
            t_last, updates_last = now, update_count
            row.update(learning_rates(agent))
            row.update(gpu_memory())
            row["online/updates"] = update_count
            row["online/recent_success"] = float(np.mean(recent_success[-20:])) if recent_success else 0.0
            train_logger.log(row, step=start_step + step)

        if step % online_eval_interval == 0 or step == online_steps:
            n = args.final_eval_trajectories if step == online_steps else args.num_eval_trajectories
            eval_logger.log(evaluate(agent, eval_env, n), step=start_step + step)
            reset_policy()  # the training episode goes on: plan a new chunk from its current state

    online_logger.close()
    return dump_log(agent, train_logger, eval_logger, config, args.save_dir)


def setup_arguments(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", type=str, default='sacbc')
    parser.add_argument("--env_name", type=str, default='cube-single-play-singletask-task1-v0')
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run_group", type=str, default='Debug')
    parser.add_argument("--no_gpu", action="store_true")
    parser.add_argument("--which_gpu", default=0)
    parser.add_argument("--offline_training_steps", type=int, default=500000)  # Should be 500k to pass the autograder
    parser.add_argument("--online_training_steps", type=int, default=100000)  # Should be 100k to pass the autograder
    parser.add_argument("--replay_buffer_capacity", type=int, default=1000000)
    parser.add_argument("--log_interval", type=int, default=10000)
    parser.add_argument("--eval_interval", type=int, default=100000)
    parser.add_argument("--num_eval_trajectories", type=int, default=25)  # Should be greater than or equal to 20 to pass autograder

    # Online retention of offline data
    parser.add_argument("--offline_data", type=int, default=0,
                        help="number of random offline transitions copied into the online replay buffer (Section 4.1)")

    # WSRL
    parser.add_argument("--wsrl_steps", type=int, default=0,
                        help="online steps that only collect data with the offline policy, no update (Section 4.2)")

    # Lesson additions: online evaluation grid, final evaluation size, resume from a saved offline phase,
    # update-to-data ratio and symmetric offline sampling (Part III), output root.
    parser.add_argument("--online_eval_interval", type=int, default=None)
    parser.add_argument("--final_eval_trajectories", type=int, default=None)
    parser.add_argument("--from_offline", type=str, default=None,
                        help="run folder of a finished offline phase: load agent_offline.pt, skip the offline loop")
    parser.add_argument("--utd", type=int, default=1, help="gradient updates per online environment step")
    parser.add_argument("--offline_ratio", type=float, default=0.0,
                        help="share of each online batch drawn from the offline dataset (0: replay buffer only)")
    parser.add_argument("--save_root", type=str, default="exp")
    parser.add_argument("--no_tqdm", action="store_true")
    parser.add_argument("--online_log_interval", type=int, default=None, help="default: --log_interval")
    parser.add_argument("--cuda_graph", type=int, default=1, help="1: replay each update as one CUDA graph")
    parser.add_argument("--tf32", type=int, default=1,
                        help="1: float32 matrix products on TF32 tensor cores (10-bit mantissa), as JAX does by default")

    parser.add_argument("--deterministic", type=int, default=0,
                        help="1: no torch.compile, an exact repeat on the same GPU type and CPU type")

    # IFQL
    parser.add_argument("--expectile", type=float, default=None)

    # FQL / QSM
    parser.add_argument("--alpha", type=float, default=None)

    # QSM
    parser.add_argument("--inv_temp", type=float, default=None)

    # DSRL
    parser.add_argument("--noise_scale", type=float, default=None)

    # Own method (Part III)
    parser.add_argument("--num_samples", type=int, default=None, help="best-of-N candidates (IFQL, own method)")
    parser.add_argument("--online_alpha", type=float, default=None, help="BC coefficient in the online phase")
    parser.add_argument("--num_critics", type=int, default=None, help="critic ensemble size (own method)")
    parser.add_argument("--chunk_length", type=int, default=None, help="action chunk length h (own method)")

    # For njobs mode (optional)
    parser.add_argument("--njobs", type=int, default=None)
    parser.add_argument("job_specs", nargs="*")

    args = parser.parse_args(args=args)

    return args


def main(args):
    if args.deterministic:
        use_builtin_kernels()
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32)
    # Optional upper limit (MiB) of the PyTorch memory of this process, for a GPU that also serves other jobs.
    limit_mib = float(os.environ.get("O2O_GPU_MEM_MIB", 0))
    if limit_mib > 0 and torch.cuda.is_available():
        total_mib = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, limit_mib / total_mib))
    # Create directory for logging
    logdir_prefix = args.save_root  # "exp" by default, as upstream

    config_kwargs = {}
    if args.num_critics is not None:
        config_kwargs["num_critics"] = args.num_critics
    if args.chunk_length is not None:
        config_kwargs["chunk_length"] = args.chunk_length
    config = configs.configs[args.base_config](args.env_name, **config_kwargs)

    # Set common config values from args for autograder
    config['seed'] = args.seed
    config['run_group'] = args.run_group
    config['offline_training_steps'] = args.offline_training_steps
    config['online_training_steps'] = args.online_training_steps
    config['log_interval'] = args.log_interval
    config['eval_interval'] = args.eval_interval
    config['num_eval_trajectories'] = args.num_eval_trajectories
    config['replay_buffer_capacity'] = args.replay_buffer_capacity

    # Additional config values
    config['offline_data'] = args.offline_data
    config['wsrl_steps'] = args.wsrl_steps
    config['utd'] = args.utd
    config['offline_ratio'] = args.offline_ratio
    config['online_eval_interval'] = args.online_eval_interval or args.eval_interval
    config['from_offline'] = args.from_offline
    if args.final_eval_trajectories is None:
        args.final_eval_trajectories = args.num_eval_trajectories
    config['final_eval_trajectories'] = args.final_eval_trajectories

    exp_name = f"sd{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{config['log_name']}"
    if args.exp_name is not None:
        exp_name = f"{args.exp_name}_sd{args.seed}"

    # Override agent hyperparameters if specified
    if args.expectile is not None:
        config['agent_kwargs']['expectile'] = args.expectile
        exp_name = f"{exp_name}_e{args.expectile}"
    if args.alpha is not None:
        config['agent_kwargs']['alpha'] = args.alpha
        exp_name = f"{exp_name}_a{args.alpha}"
    if args.inv_temp is not None:
        config['agent_kwargs']['inv_temp'] = args.inv_temp
        exp_name = f"{exp_name}_i{args.inv_temp}"
    if args.noise_scale is not None:
        config['agent_kwargs']['noise_scale'] = args.noise_scale
        exp_name = f"{exp_name}_n{args.noise_scale}"
    if args.num_samples is not None:
        config['agent_kwargs']['num_samples'] = args.num_samples
    if args.online_alpha is not None:
        config['agent_kwargs']['online_alpha'] = args.online_alpha
    if args.online_training_steps > 0:
        exp_name = f"{exp_name}_online"
    if args.offline_training_steps > 0:
        exp_name = f"{exp_name}_offline"

    setup_wandb(project='cs185_default_project', name=exp_name, group=args.run_group, config=config,
                mode=os.environ.get("WANDB_MODE", "disabled"))
    args.save_dir = os.path.join(logdir_prefix, args.run_group, exp_name)
    os.makedirs(args.save_dir, exist_ok=True)
    # One writer for one run folder: a second process would mix its lines into train.csv and eval.csv.
    lock = RunLock(args.save_dir)
    try:
        lock.acquire()
    except RunLocked as err:
        print(f"[run lock] {err}", flush=True)
        sys.exit(EXIT_LOCKED)
    atexit.register(lock.release)
    args.writer = make_writer(config["agent"], args.exp_name or config["log_name"], args.seed, args.save_dir,
                              remove_functions(config))
    train_logger = Logger(os.path.join(args.save_dir, 'train.csv'), args.writer, "train")
    eval_logger = Logger(os.path.join(args.save_dir, 'eval.csv'), args.writer, "eval")

    start_step = 0
    agent_path = None
    if args.from_offline is not None:
        # The offline phase of this configuration ran before: reuse its weights and its log rows.
        agent_path = os.path.join(args.from_offline, "agent_offline.pt")
        copy_offline_rows(args.from_offline, train_logger, eval_logger, args.offline_training_steps)
        start_step = args.offline_training_steps
    elif args.offline_training_steps > 0:
        print(f"Running offline training loop with {args.offline_training_steps} steps")
        agent_path = run_offline_training_loop(config, train_logger, eval_logger, args, start_step=0)
        start_step = args.offline_training_steps

    if args.online_training_steps > 0:
        print(f"Running online training loop with {args.online_training_steps} steps")
        run_online_training_loop(config, train_logger, eval_logger, args, agent_path, start_step=start_step)
    else:
        # Offline only: keep the same files as a full run.
        agent = make_agent(config, config["make_env_and_dataset"]()[1])
        agent.load_state_dict(torch.load(agent_path, map_location=ptu.device))
        dump_log(agent, train_logger, eval_logger, config, args.save_dir)

    args.writer.close()
    with open(os.path.join(args.save_dir, "done.json"), "w") as f:
        json.dump({"finished": datetime.now().isoformat(timespec="seconds")}, f)


if __name__ == "__main__":
    args = setup_arguments()
    if args.njobs is not None and len(args.job_specs) > 0:
        # Run n jobs in parallel
        from scripts.run_njobs import main_njobs
        main_njobs(job_specs=args.job_specs, njobs=args.njobs)
    else:
        # Run a single job
        main(args)
