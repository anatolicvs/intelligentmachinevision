"""Evaluate an Asimov 1 policy of `train_asimov.py` on fixed velocity commands, and read its training log.

Run from the repository root with the mjlab environment:

    python -m integrations.asimov_1.eval_asimov --run RUN_DIR --out results/train.json

For each command the script starts `--envs` robots for `--seconds` seconds of play mode (no
pushes, no observation noise) with the same command for every robot. It counts the robots that fall (tilt above 45 deg) and averages
the measured body velocity over the second half. The same runs with a zero action (the home pose
held by the PD actuators alone) give the baseline. The script also reads the TensorBoard log of
the run: mean reward and mean episode length over the iterations.
"""

import argparse
import glob
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from integrations.asimov_1 import mjlab_task
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

COMMANDS = {  # name: (vx m/s, vy m/s, yaw rate rad/s)
    "stand": (0.0, 0.0, 0.0),
    "forward_0.3": (0.3, 0.0, 0.0),
    "forward_0.5": (0.5, 0.0, 0.0),
    "forward_0.8": (0.8, 0.0, 0.0),
    "backward_0.5": (-0.5, 0.0, 0.0),
    "left_0.3": (0.0, 0.3, 0.0),
    "left_0.5": (0.0, 0.5, 0.0),
    "turn_0.5": (0.0, 0.0, 0.5),
}


def make_env(cmd, envs, device):
    cfg = load_env_cfg(mjlab_task.TASK_ID, play=True)
    cfg.scene.num_envs = envs
    cfg.episode_length_s = 1e6
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (cmd[0], cmd[0])
    twist.ranges.lin_vel_y = (cmd[1], cmd[1])
    twist.ranges.ang_vel_z = (cmd[2], cmd[2])
    twist.rel_standing_envs = 0.0
    twist.rel_heading_envs = 0.0
    twist.rel_forward_envs = 0.0  # the G1 task gives 20 % of the robots a forward-only command
    twist.rel_world_envs = 0.0
    twist.init_velocity_prob = 0.0
    twist.heading_command = False
    twist.ranges.heading = None
    twist.resampling_time_range = (1e6, 1e6)
    cfg.events.pop("reset_base", None)  # start every robot at the origin, facing +x
    return ManagerBasedRlEnv(cfg=cfg, device=device)


def rollout(policy, cmd, envs, seconds, device):
    env = make_env(cmd, envs, device)
    agent_cfg = load_rl_cfg(mjlab_task.TASK_ID)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    if policy == "zero":
        def act(obs):
            return torch.zeros(wrapped.unwrapped.action_space.shape, device=device)
    else:
        runner = (load_runner_cls(mjlab_task.TASK_ID))(wrapped, asdict(agent_cfg), device=device)
        runner.load(policy, load_cfg={"actor": True}, strict=True, map_location=device)
        act = runner.get_inference_policy(device=device)
    obs, _ = wrapped.reset()
    robot = env.scene["robot"]
    applied = env.command_manager.get_term("twist").command.clone()
    steps = int(seconds / env.step_dt)
    fallen = torch.zeros(envs, dtype=torch.bool, device=device)
    vel = []
    with torch.inference_mode():
        for k in range(steps):
            obs, _, dones, extras = wrapped.step(act(obs))
            fallen |= dones.bool() & ~extras.get("time_outs", torch.zeros_like(fallen))
            if k >= steps // 2:
                v = torch.cat([robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:3]], 1)
                vel.append(v[~fallen].mean(0) if (~fallen).any() else torch.full((3,), float("nan"), device=device))
    wrapped.close()
    v = torch.stack(vel).mean(0).tolist()
    return dict(command=list(cmd), applied_command=[round(float(x), 4) for x in applied.mean(0)],
                applied_spread=round(float((applied - applied.mean(0)).abs().max()), 4), fell=int(fallen.sum()), robots=envs,
                mean_velocity=[round(x, 4) for x in v],
                error=[round(a - b, 4) for a, b in zip(v, cmd)])


def read_log(run):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    files = sorted(glob.glob(os.path.join(run, "events.out.tfevents.*")))
    if not files:
        return {}
    acc = EventAccumulator(files[-1], size_guidance={"scalars": 0})
    acc.Reload()
    out = {}
    for tag in acc.Tags()["scalars"]:
        if tag in ("Train/mean_reward", "Train/mean_episode_length", "Perf/total_fps", "Loss/learning_rate"):
            ev = acc.Scalars(tag)
            out[tag] = dict(steps=[e.step for e in ev], values=[round(e.value, 4) for e in ev],
                            seconds=round(ev[-1].wall_time - ev[0].wall_time, 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder with model_*.pt files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    ckpts = sorted(Path(args.run).glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    ckpt = str(ckpts[-1])
    t0 = time.time()
    result = dict(task=mjlab_task.TASK_ID, checkpoint=Path(ckpt).name, envs=args.envs, seconds=args.seconds,
                  device=torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
                  trained={}, zero_action={}, log=read_log(args.run))
    for name, cmd in COMMANDS.items():
        result["trained"][name] = rollout(ckpt, cmd, args.envs, args.seconds, device)
        result["zero_action"][name] = rollout("zero", cmd, args.envs, args.seconds, device)
        print(name, result["trained"][name], "zero:", result["zero_action"][name]["fell"], flush=True)
    result["eval_seconds"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
