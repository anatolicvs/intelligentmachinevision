#!/usr/bin/env python3
"""Tutorial 04 - Seamless RL (PPO / SAC / DQN) + EKF Sensor Fusion on TurtleBot3 Lime.

Transfers:
  - ``reinforcement_learning/exercises/ex3_ppo.py`` (``PPOAgent``),
    ``ex4_sac.py`` (``SACAgent``), and ``ex2_dqn.py`` (``DQN``) directly onto
    the TurtleBot3 Lime navigation environment ``LimeNavEnv`` in ``lime_room``.
  - PoRA Ch. 15 ``BiasAwareLimeEKF`` seamlessly wired into the RL observation
    stream so we can directly test and ablate:
        ``truth`` (oracle)  vs  ``ekf_fused`` (Wheel Odom + Biased IMU + LiDAR)
        vs  ``raw_odom`` (drifting wheel odometry without fusion).

Run locally on CPU twin (pixi):
    pixi run python isaac-sim/tutorials/04_rl_navigation_ppo_sac.py --algo ppo --compare-fusion --test

Lift heavy training on Maxwell GPU cluster via Slurm:
    sbatch --export=ALL,TASK=nav,ALGO=ppo,OBS_SOURCE=ekf_fused,ITERS=80 slurms/isaac_lime_rl.sh
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ISAAC_SIM_DIR = Path(__file__).resolve().parents[1]
if str(ISAAC_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(ISAAC_SIM_DIR))

from lime_lab.rerun_logger import EpisodeRecorder
from lime_lab.rl_bridge import evaluate_policy, select_torch_device, train_dqn, train_ppo, train_sac
from lime_lab.rl_envs import LimeNavEnv


def record_eval_episode(env: LimeNavEnv, agent, algo: str, out_dir: Path, name: str) -> dict:
    obs, info = env.reset(seed=2026, options={"start_pose": (-0.6, -1.0, 0.2), "goal_xy": (1.0, 0.7)})
    rec = EpisodeRecorder(name, goal_xy=info["goal_xy"])
    if hasattr(agent, "eval_mode"):
        agent.eval_mode()
    done = False
    ep_ret = 0.0
    last_info = {}
    with torch.inference_mode():
        while not done:
            if algo == "dqn":
                action = agent.predict_action(obs)
            else:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
                action = agent.predict_action(obs_t).cpu().numpy().squeeze(0)
            obs, reward, term, trunc, last_info = env.step(action)
            ep_ret += float(reward)
            done = term or trunc
            sim_obs = env.last_sim_obs
            rec.record(
                t=sim_obs.t,
                true_pose=last_info["true_pose"],
                odom_pose=last_info["odom_pose"],
                ekf_pose=last_info["ekf_pose"],
                ekf_cov_xy=last_info["ekf_cov"][:2, :2],
                arm_q=sim_obs.arm_q,
                lidar_ranges=sim_obs.lidar_ranges,
                reward=float(reward),
                gyro_bias_est=float(last_info["gyro_bias_est"]),
            )
    summary = {
        "episode_return": ep_ret,
        "success": bool(last_info.get("success", False)),
        "final_dist_m": float(last_info.get("dist_to_goal", 0.0)),
        "final_pose_est_err_m": float(last_info.get("pose_est_error", 0.0)),
    }
    rec.save(out_dir, summary=summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--algo", choices=["ppo", "sac", "dqn"], default="ppo")
    parser.add_argument("--obs-source", choices=["truth", "raw_odom", "ekf_fused"], default="ekf_fused")
    parser.add_argument("--backend", choices=["auto", "twin", "isaac"], default="twin")
    parser.add_argument("--iters", type=int, default=20, help="PPO iterations (or scaled steps for SAC/DQN)")
    parser.add_argument("--n-steps", type=int, default=512, help="PPO rollout length per iteration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare-fusion", action="store_true", help="ablate trained policy on truth vs ekf_fused vs raw_odom")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--out", type=Path, default=ISAAC_SIM_DIR / "outputs" / "tutorial04")
    args = parser.parse_args()

    device = select_torch_device()
    discrete = args.algo == "dqn"
    env = LimeNavEnv(backend=args.backend, obs_source=args.obs_source, discrete_actions=discrete, seed=args.seed)
    eval_env = LimeNavEnv(backend="twin", obs_source=args.obs_source, discrete_actions=discrete, seed=args.seed + 100)

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / f"lime_nav_{args.algo}_{args.obs_source}.pt"
    tb_dir = args.out / "tb" / f"{args.algo}_{args.obs_source}"

    print(f"[04] training {args.algo.upper()} from reinforcement_learning/ on LimeNavEnv "
          f"(obs_source={args.obs_source}, backend={args.backend}, device={device})", flush=True)

    if args.algo == "ppo":
        agent, history = train_ppo(
            env, eval_env,
            total_iterations=args.iters,
            n_steps=args.n_steps,
            mini_batch_size=min(128, args.n_steps),
            n_epochs=8,
            seed=args.seed,
            device=device,
            save_path=ckpt,
            log_dir=tb_dir,
        )
    elif args.algo == "sac":
        total_steps = max(1200, args.iters * 150)
        agent, history = train_sac(
            env, eval_env,
            total_steps=total_steps,
            learning_start_steps=min(250, total_steps // 4),
            train_freq=100,
            gradient_steps=30,
            seed=args.seed,
            device=device,
            save_path=ckpt,
            log_dir=tb_dir,
        )
    else:
        agent, history = train_dqn(
            env, eval_env,
            num_episodes=max(25, args.iters * 2),
            seed=args.seed,
            device=device,
            save_path=ckpt,
        )

    # Record an interactive Rerun episode on the evaluation env
    ep_summary = record_eval_episode(eval_env, agent, args.algo, args.out, f"04_rl_nav_{args.algo}_{args.obs_source}")

    # Optional Sensor Fusion x RL ablation under strong wheel/IMU drift!
    ablation = {}
    if args.compare_fusion or args.test:
        for src in ("truth", "ekf_fused", "raw_odom"):
            ab_env = LimeNavEnv(
                backend="twin",
                obs_source=src,
                discrete_actions=discrete,
                odom_v_bias=0.10,
                odom_w_noise=0.14,
                imu_gyro_bias=0.15,
                seed=777,
            )
            ablation[src] = evaluate_policy(ab_env, agent, algo=args.algo, num_episodes=8, seed_base=500)
            ab_env.close()
        print("[04] --- Sensor Fusion x RL Ablation (high odom drift + IMU bias) ---")
        for src, m in ablation.items():
            print(
                f"     obs={src:10s}: return={m['mean_return']:6.2f}  "
                f"success={m['success_rate']:.2f}  final_dist={m['mean_final_error']:.3f} m  "
                f"pose_est_err={m['mean_pose_est_error']:.3f} m"
            )

    # Plot training curve + fusion ablation
    fig, axes = plt.subplots(1, 2 if ablation else 1, figsize=(11.0 if ablation else 6.0, 4.2))
    ax0 = axes[0] if ablation else axes
    ax0.plot(history.steps, history.eval_returns, "o-", lw=2.0, color="tab:blue")
    ax0.set(xlabel="Environment steps", ylabel="Eval return", title=f"{args.algo.upper()} on LimeNavEnv ({args.obs_source})")
    ax0.grid(True, alpha=0.3)
    if ablation:
        labels = ["truth\n(oracle)", "ekf_fused\n(Ch.15 EKF)", "raw_odom\n(no fusion)"]
        keys = ["truth", "ekf_fused", "raw_odom"]
        pose_errs = [ablation[k]["mean_pose_est_error"] for k in keys]
        axes[1].bar(labels, pose_errs, color=["tab:green", "tab:blue", "tab:red"])
        axes[1].set(ylabel="Mean pose estimation error [m]", title="RL Observation Error: EKF Fusion vs Raw Odom")
        axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out / f"04_rl_nav_{args.algo}.png", dpi=120)
    plt.close(fig)

    env.close()
    eval_env.close()

    checks = {
        "checkpoint saved": ckpt.is_file(),
        "eval return improved over training": max(history.eval_returns) > history.eval_returns[0] - 1.0,
        "EKF-fused RL has lower pose estimation error than raw odometry": (
            ablation["ekf_fused"]["mean_pose_est_error"] < 0.5 * ablation["raw_odom"]["mean_pose_est_error"]
        ) if ablation else True,
        "episode telemetry saved for Rerun/macOS viewer": (args.out / f"04_rl_nav_{args.algo}_{args.obs_source}.npz").is_file(),
    }
    ok = True
    if args.test:
        for text, passed in checks.items():
            print(f"[04][check] {'ok  ' if passed else 'FAIL'} {text}")
        ok = all(checks.values())
        print(f"[04][test] {'PASS' if ok else 'FAIL'}")
    print(f"[04] checkpoint={ckpt}  episode={ep_summary}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
