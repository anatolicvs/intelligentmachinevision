#!/usr/bin/env python3
"""Tutorial 05: train PPO or SAC to reach a point with the 6-DoF arm of the TurtleBot3 Lime.

The agents come from ``reinforcement_learning/exercises/``, the task is ``LimeArmReachEnv``. For comparison the script
solves the same kind of target with ``top_down_ik`` (closed form) and ``dls_ik`` (damped least squares).
The IK errors come from the kinematic model alone. The error of the policy is measured on the simplified twin, which
also has the servo dynamics.

On the CPU:
    pixi run python isaac-sim/tutorials/05_rl_arm_reaching_ppo_sac.py --algo ppo --test

Longer training as a Slurm job:
    sbatch --export=ALL,TASK=arm,ALGO=sac,ITERS=60 slurms/isaac_lime_rl.sh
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

from lime_lab import constants as C
from lime_lab.kinematics import arm_fk, dls_ik, top_down_ik
from lime_lab.rerun_logger import EpisodeRecorder
from lime_lab.rl_bridge import evaluate_policy, select_torch_device, train_ppo, train_sac
from lime_lab.rl_envs import LimeArmReachEnv


def benchmark_ik_baselines(num_targets: int = 12, seed: int = 123) -> dict:
    """Mean position error [m] of ``top_down_ik`` and ``dls_ik`` on random targets, computed with ``arm_fk``."""
    rng = np.random.default_rng(seed)
    ana_errs, dls_errs = [], []
    for _ in range(num_targets):
        for _try in range(50):
            x = float(rng.uniform(0.11, 0.21))
            y = float(rng.uniform(-0.10, 0.10))
            z = float(rng.uniform(0.05, 0.18))
            q_ana = top_down_ik(x, y, z, 0.0)
            if q_ana is not None:
                target = np.array([x, y, z])
                ee_ana, _, _ = arm_fk(q_ana)
                ana_errs.append(float(np.linalg.norm(ee_ana - target)))
                _q_dls, err_dls = dls_ik(C.ARM_HOME, target)
                dls_errs.append(err_dls)
                break
    return {
        "analytical_top_down_ik_err_m": float(np.mean(ana_errs)),
        "numerical_dls_ik_err_m": float(np.mean(dls_errs)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--backend", choices=["auto", "twin", "isaac"], default="twin")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--out", type=Path, default=ISAAC_SIM_DIR / "outputs" / "tutorial05")
    args = parser.parse_args()

    device = select_torch_device()
    env = LimeArmReachEnv(backend=args.backend, seed=args.seed)
    eval_env = LimeArmReachEnv(backend="twin", seed=args.seed + 100)
    ik_bench = benchmark_ik_baselines()

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / f"lime_arm_{args.algo}.pt"
    tb_dir = args.out / "tb" / f"arm_{args.algo}"

    print(
        f"[05] baselines: analytical top_down_ik={ik_bench['analytical_top_down_ik_err_m'] * 1000:.3f} mm | "
        f"DLS IK={ik_bench['numerical_dls_ik_err_m'] * 1000:.3f} mm",
        flush=True,
    )
    print(f"[05] training {args.algo.upper()} on LimeArmReachEnv (19-D obs / 6-D act, device={device})", flush=True)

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
    else:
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

    final_metrics = evaluate_policy(eval_env, agent, algo=args.algo, num_episodes=10, seed_base=900)

    obs, _ = eval_env.reset(seed=999, options={"target_pos": [0.16, 0.02, 0.11]})
    rec = EpisodeRecorder(f"05_rl_arm_{args.algo}")
    agent.eval_mode()
    done = False
    with torch.inference_mode():
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
            action = agent.predict_action(obs_t).cpu().numpy().squeeze(0)
            obs, rew, term, trunc, info = eval_env.step(action)
            done = term or trunc
            rec.record(t=eval_env.step_count * eval_env.ctrl_dt, true_pose=np.zeros(3), arm_q=info["arm_q"], reward=float(rew))
    rec.save(args.out, summary={"rl_final": final_metrics, "ik_baselines": ik_bench})

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(history.steps, [e * 100.0 for e in history.eval_metric], "o-", lw=2.0, label=f"{args.algo.upper()} on the twin")
    ax.axhline(ik_bench["numerical_dls_ik_err_m"] * 100.0, color="tab:green", ls="--", label="dls_ik, kinematic model only")
    ax.set(xlabel="Environment steps", ylabel="Mean error at the end of an episode [cm]", title="Tutorial 05: reaching with the 6-DoF arm")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / f"05_rl_arm_{args.algo}.png", dpi=120)
    plt.close(fig)

    env.close()
    eval_env.close()

    checks = {
        f"top_down_ik: error below 1 mm ({ik_bench['analytical_top_down_ik_err_m'] * 1000:.3f} mm)": ik_bench["analytical_top_down_ik_err_m"] < 1e-3,
        f"dls_ik: error below 5 mm ({ik_bench['numerical_dls_ik_err_m'] * 1000:.2f} mm)": ik_bench["numerical_dls_ik_err_m"] < 5e-3,
        "checkpoint saved": ckpt.is_file(),
        f"best evaluation error below the first one ({min(history.eval_metric) * 100:.1f} < {history.eval_metric[0] * 100:.1f} cm)": (
            min(history.eval_metric) < history.eval_metric[0]
        ),
    }
    ok = True
    if args.test:
        for text, passed in checks.items():
            print(f"[05][check] {'ok  ' if passed else 'FAIL'} {text}")
        ok = all(checks.values())
        print(f"[05][test] {'PASS' if ok else 'FAIL'}")
    print(f"[05] mean error of the trained policy: {final_metrics['mean_final_error'] * 100:.2f} cm  outputs={args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
