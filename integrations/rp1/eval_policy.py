"""Evaluate the ONNX policies that roboparty_inference ships, in plain CPU MuJoCo (ours).

Each episode has its own seed and one velocity command. The script counts falls and measures the
command tracking error, the use of the torque limit and the use of the velocity limit.

Usage (from the repository root):
  PY=/data/dust/group/it/crystalsfirst/aytac/rp1/venv/bin/python
  $PY integrations/rp1/eval_policy.py --all                       # the six velocity policies, both timings
  $PY integrations/rp1/eval_policy.py --robot rp1_24dof --config default --episodes 20
  $PY integrations/rp1/eval_policy.py --robot rp1_24dof --config default --trace /tmp/rp1_walk.npz

Outputs: integrations/rp1/results/policy_eval.json (--all) or the file given with --out.
"""

from __future__ import annotations

import argparse
import pathlib
import platform
import time

import numpy as np

import rp1_common as rc
from policy_runner import ObservationStack, OnnxPolicy, Rp1Simulation, Timing

# (robot directory, config name, model variant). Velocity command policies with a plain layout.
VELOCITY_POLICIES = [
    ("rp1_24dof", "default", "24dof"),
    ("rp1_24dof", "rough", "24dof"),
    ("rp1_24dof", "amp", "24dof"),
    ("rp1_24dof", "soft", "24dof"),
    ("rp1", "default", "28dof"),
    ("rp1", "rough", "28dof"),
]
# Policy files that this script does not run, with the reason.
NOT_EVALUATED = {
    "rp1_24dof/policy_interrupt.onnx": "arm interrupt policy; the arm targets come from a ROS topic",
    "rp1_24dof/policy_wave.onnx": "motion tracking policy; needs the motion_command field from wave.npz",
    "rp1_24dof/policy_ufo.onnx": "behavior foundation model; needs a latent vector and sparse history taps",
}
SETTLE_SECONDS = 2.0
SOURCE_LINES = {
    "ang_vel": "roboparty_inference/src/obs_manager.cpp:190-195",
    "gravity_b": "roboparty_inference/src/obs_manager.cpp:197-211",
    "cmd_vel": "roboparty_inference/src/obs_manager.cpp:213-218",
    "dof_pos": "roboparty_inference/src/obs_manager.cpp:220-224",
    "dof_vel": "roboparty_inference/src/obs_manager.cpp:234-239",
    "last_action": "roboparty_inference/src/obs_manager.cpp:241-246",
    "interrupt": "roboparty_inference/src/obs_manager.cpp:248-250",
}


def episode_commands(cfg: rc.DeployConfig, episodes: int, seed0: int) -> list[np.ndarray]:
    """Eight fixed commands at the limits of the command range, then random commands inside it."""
    low, high = cfg.clip_cmd[:, 0], cfg.clip_cmd[:, 1]
    fixed = [
        [0.0, 0.0, 0.0],
        [high[0], 0.0, 0.0], [low[0], 0.0, 0.0],
        [0.0, high[1], 0.0], [0.0, low[1], 0.0],
        [0.0, 0.0, high[2]], [0.0, 0.0, low[2]],
        [0.5 * high[0], 0.0, 0.5 * high[2]],
    ]
    commands = [np.array(c) for c in fixed[:episodes]]
    for episode in range(len(commands), episodes):
        rng = np.random.default_rng(seed0 + episode)
        commands.append(rng.uniform(low, high))
    return commands


def run_episode(sim: Rp1Simulation, command: np.ndarray, seed: int, seconds: float, trace: dict | None = None) -> dict:
    """One episode with one command. Returns the metrics of this episode."""
    rng = np.random.default_rng(seed)
    sim.reset(rng, joint_noise=0.05, yaw=float(rng.uniform(-np.pi, np.pi)))
    sim.set_command(command)
    steps = int(round(seconds / sim.timing.policy_dt))
    settle = int(round(SETTLE_SECONDS / sim.timing.policy_dt))
    velocity, torque_ratio, speed_ratio, heights = [], [], [], []
    saturated_steps = control_steps = 0
    fell_at = None
    start_xy = sim.data.qpos[sim.qadr:sim.qadr + 2].copy()
    for step in range(steps):
        sim.policy_step()
        for _ in range(sim.timing.decimation):
            sim.control_step()
            ratio = np.abs(sim.torque) / sim.joints.torque_limit
            torque_ratio.append(ratio)
            speed_ratio.append(np.abs(sim.joint_vel) / sim.velocity_limit)
            saturated_steps += int(np.any(ratio >= 1.0))
            control_steps += 1
        velocity.append(np.concatenate([sim.base_lin_vel_yaw_frame(), [sim.base_ang_vel[2]]]))
        heights.append(float(sim.data.qpos[sim.qadr + 2]))
        if trace is not None:
            trace["time"].append((step + 1) * sim.timing.policy_dt)
            trace["qpos"].append(sim.data.qpos.copy())
            trace["torque"].append(sim.torque.copy())
            trace["base_velocity"].append(velocity[-1].copy())
        if sim.fallen() or not np.all(np.isfinite(sim.data.qpos)):
            fell_at = (step + 1) * sim.timing.policy_dt
            break
    velocity = np.array(velocity)
    torque_ratio, speed_ratio = np.array(torque_ratio), np.array(speed_ratio)
    out = {
        "seed": seed,
        "command": [float(c) for c in sim.command],
        "fell": fell_at is not None,
        "fall_time_s": fell_at,
        "seconds": float(len(velocity) * sim.timing.policy_dt),
        "distance_m": float(np.linalg.norm(sim.data.qpos[sim.qadr:sim.qadr + 2] - start_xy)),
        "base_height_mean_m": float(np.mean(heights)),
        "torque_ratio_max": float(torque_ratio.max()),
        "torque_ratio_max_joint": sim.joints.names[int(torque_ratio.max(axis=0).argmax())],
        "torque_saturated_step_fraction": saturated_steps / max(control_steps, 1),
        "velocity_ratio_max": float(speed_ratio.max()),
        "velocity_ratio_max_joint": sim.joints.names[int(speed_ratio.max(axis=0).argmax())],
    }
    if len(velocity) > settle and fell_at is None:
        window = velocity[settle:]
        error = window - sim.command
        out["mean_velocity"] = [float(v) for v in window.mean(axis=0)]
        out["mean_velocity_error"] = [float(v) for v in np.abs(window.mean(axis=0) - sim.command)]
        out["rms_velocity_error"] = [float(v) for v in np.sqrt(np.mean(error ** 2, axis=0))]
    return out


def aggregate(episodes: list[dict]) -> dict:
    tracked = [e for e in episodes if "mean_velocity_error" in e]
    mean_error = np.array([e["mean_velocity_error"] for e in tracked]) if tracked else np.full((1, 3), np.nan)
    rms_error = np.array([e["rms_velocity_error"] for e in tracked]) if tracked else np.full((1, 3), np.nan)
    worst = max(tracked, key=lambda e: float(np.linalg.norm(e["mean_velocity_error"])), default=None)
    return {
        "episodes": len(episodes),
        "worst_episode": None if worst is None else {
            "seed": worst["seed"], "command": worst["command"], "mean_velocity": worst["mean_velocity"]},
        "falls": int(sum(e["fell"] for e in episodes)),
        "fall_seeds": [e["seed"] for e in episodes if e["fell"]],
        "episodes_with_tracking": len(tracked),
        "mean_velocity_error_vx_vy_wz": [float(v) for v in mean_error.mean(axis=0)],
        "worst_mean_velocity_error_vx_vy_wz": [float(v) for v in mean_error.max(axis=0)],
        "rms_velocity_error_vx_vy_wz": [float(v) for v in rms_error.mean(axis=0)],
        "torque_ratio_max": float(max(e["torque_ratio_max"] for e in episodes)),
        "torque_ratio_max_joint": max(episodes, key=lambda e: e["torque_ratio_max"])["torque_ratio_max_joint"],
        "torque_saturated_step_fraction": float(np.mean([e["torque_saturated_step_fraction"] for e in episodes])),
        "velocity_ratio_max": float(max(e["velocity_ratio_max"] for e in episodes)),
        "velocity_ratio_max_joint": max(episodes, key=lambda e: e["velocity_ratio_max"])["velocity_ratio_max_joint"],
    }


def layout_tables(cfg: rc.DeployConfig, joint_names: list[str]) -> dict:
    """The observation and action layout of one policy, with the source line of each field."""
    stack = ObservationStack(cfg.obs_layout, cfg.frame_stack, cfg.stack_order)
    config = str(cfg.path.relative_to(rc.INFERENCE_DIR.parent))
    observation = [dict(row, source=SOURCE_LINES.get(row["field"], "")) for row in stack.layout_table()]
    # Joint names only. The gains, the scale and the default pose stay in the GPL config file;
    # config_lines gives the line of each key.
    action = [{"index": i, "joint": joint_names[int(cfg.usd2urdf[i])]} for i in range(cfg.joint_num)]
    return {
        "config_file": config,
        "config_lines": config_key_lines(cfg.path),
        "observation_size": cfg.obs_size, "frame_size": cfg.frame_size, "frames": cfg.frame_stack,
        "stack_order": cfg.stack_order,
        "stack_order_source": "roboparty_inference/src/inference_node.cpp:35-62",
        "observation": observation,
        "action_rule": "target = default + scale * clip(output, -clip_actions, clip_actions) * action_rescale",
        "action_rule_source": "roboparty_inference/src/inference_node.cpp:523-528",
        "action": action,
    }


def config_key_lines(path: pathlib.Path) -> dict[str, int]:
    """Line number of each parameter key in a deploy config file."""
    keys = ("obs_layouts", "frame_stacks", "obs_stack_orders", "act_alpha", "decimation", "dt", "action_scale",
            "clip_actions", "usd2urdf", "clip_cmd", "joint_default_angle", "kp", "kd", "gravity_z_upper")
    lines = {}
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        key = line.strip().split(":", 1)[0]
        if key in keys and key not in lines:
            lines[key] = number
    return lines


def evaluate(robot: str, config: str, variant_key: str, timing_name: str, episodes: int, seconds: float,
             seed0: int, policy_file: pathlib.Path | None = None, trace_path: pathlib.Path | None = None,
             trace_episode: int = 1) -> dict:
    cfg = rc.load_deploy_config(robot, config)
    variant = rc.VARIANTS[variant_key]
    path = policy_file or rc.policy_path(robot, cfg.model_names[0])
    policy = OnnxPolicy(path, cfg.obs_size, cfg.joint_num)
    timing = Timing.deploy(cfg) if timing_name == "deploy" else Timing.train()
    sim = Rp1Simulation(variant, cfg, policy, timing)
    commands = episode_commands(cfg, episodes, seed0)
    rows = []
    for episode, command in enumerate(commands):
        trace = None
        if trace_path is not None and episode == trace_episode:
            trace = {"time": [], "qpos": [], "torque": [], "base_velocity": []}
        rows.append(run_episode(sim, command, seed0 + episode, seconds, trace))
        if trace is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                trace_path, time=np.array(trace["time"]), qpos=np.array(trace["qpos"]),
                torque=np.array(trace["torque"]), base_velocity=np.array(trace["base_velocity"]),
                command=sim.command, joint_names=np.array(sim.joints.names), joint_qpos_address=sim.joints.qpos,
                variant=variant.key, policy=str(path), timing=timing.name)
    # latency of one policy call on one CPU thread
    obs = np.zeros(cfg.obs_size, dtype=np.float32)
    start = time.perf_counter()
    for _ in range(200):
        policy(obs)
    latency_ms = (time.perf_counter() - start) / 200 * 1000.0
    try:
        policy_name = str(path.relative_to(rc.INFERENCE_DIR.parent))
    except ValueError:
        policy_name = str(path)
    return {
        "robot": robot, "config": config, "variant": variant.key, "model_file": variant.mjcf,
        "policy_file": policy_name, "policy_bytes": path.stat().st_size,
        "timing": dataclasses_dict(timing), "seconds_per_episode": seconds, "settle_seconds": SETTLE_SECONDS,
        "fall_rule": f"gravity_b.z > {cfg.gravity_z_upper} (roboparty_inference/src/obs_manager.cpp:203-207)",
        "command_range_vx_vy_wz": cfg.clip_cmd.tolist(),
        "policy_latency_ms": latency_ms,
        "summary": aggregate(rows),
        "episodes": rows,
        "layout": layout_tables(cfg, sim.joints.names),
    }


def dataclasses_dict(timing: Timing) -> dict:
    return {"name": timing.name, "timestep_s": timing.timestep, "decimation": timing.decimation,
            "target_low_pass_alpha": timing.alpha, "policy_rate_hz": 1.0 / timing.policy_dt}


def print_summary(result: dict) -> None:
    s = result["summary"]
    error = s["mean_velocity_error_vx_vy_wz"]
    print(f"[rp1_eval] {result['robot']:9s} {result['config']:7s} timing {result['timing']['name']:6s} "
          f"episodes {s['episodes']:2d} falls {s['falls']:2d}  "
          f"error vx {error[0]:.3f} vy {error[1]:.3f} m/s wz {error[2]:.3f} rad/s  "
          f"torque use {s['torque_ratio_max']:.2f} ({s['torque_ratio_max_joint']})  "
          f"velocity use {s['velocity_ratio_max']:.2f}  policy {result['policy_latency_ms']:.3f} ms", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--all", action="store_true", help="evaluate the six velocity policies with both timings")
    parser.add_argument("--robot", default="rp1_24dof", choices=["rp1", "rp1_24dof"])
    parser.add_argument("--config", default="default")
    parser.add_argument("--variant", default=None, help="model variant; default: 24dof or 28dof from --robot")
    parser.add_argument("--policy", type=pathlib.Path, default=None, help="ONNX file; default: the file of the config")
    parser.add_argument("--timing", default="deploy", choices=["deploy", "train"])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--seed0", type=int, default=1000)
    parser.add_argument("--trace", type=pathlib.Path, default=None, help="write the states of one episode (.npz)")
    parser.add_argument("--trace-episode", type=int, default=1, help="episode index for --trace (1: forward walk)")
    parser.add_argument("--all-episodes", action="store_true",
                        help="with --all: keep the rows of each episode for all policies and timings")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    header = {
        "generated_by": "integrations/rp1/eval_policy.py",
        "host": platform.node(),
        "inference_commit": _git_head(rc.INFERENCE_DIR),
        "description_commit": _git_head(rc.DESCRIPTION_DIR),
        "licenses": rc.LICENSES,
        "not_evaluated": NOT_EVALUATED,
        "simulation": "plain CPU MuJoCo, flat floor, friction 1.0, no pushes, no randomization, PD torque "
                      "clipped at the peak torque of the MJCF motor",
    }
    if args.all:
        import mujoco
        header["mujoco_version"] = mujoco.__version__
        results = []
        for robot, config, variant in VELOCITY_POLICIES:
            for timing in ("deploy", "train"):
                result = evaluate(robot, config, variant, timing, args.episodes, args.seconds, args.seed0)
                print_summary(result)
                if timing == "train":                      # keep the file small
                    result.pop("layout")
                if not args.all_episodes and (timing == "train" or config != "default"):
                    result.pop("episodes")                  # the summary keeps falls, mean and worst errors
                results.append(result)
        out = args.out or rc.RESULTS_DIR / "policy_eval.json"
        payload = {**header, "results": results}
    else:
        variant = args.variant or ("24dof" if args.robot == "rp1_24dof" else "28dof")
        result = evaluate(args.robot, args.config, variant, args.timing, args.episodes, args.seconds, args.seed0,
                          args.policy, args.trace, args.trace_episode)
        print_summary(result)
        out = args.out
        payload = {**header, "results": [result]}
    if out is not None:
        rc.dump_json(out, payload)
        print(f"[rp1_eval] wrote {out}")


def _git_head(path: pathlib.Path) -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


if __name__ == "__main__":
    main()
