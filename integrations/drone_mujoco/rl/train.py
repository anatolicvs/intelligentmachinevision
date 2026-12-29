"""Train PPO on the X2 gate course.

    python -m integrations.drone_mujoco.rl.train --stage A --steps 30000000 --seed 0 --run-dir RUN

Stages (x2_gate_env.stage_config):
  A        nominal: fixed rotated track, nominal vehicle, no wind, no noise, no latency
  B        randomized: random rotated tracks, domain randomisation, Dryden wind, latency, sensor noise;
           starts from the weights and the observation normaliser of a stage A checkpoint (--init)
  scratch  the randomized condition of B, from random weights
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

from integrations.drone_mujoco.rl.ppo import PPOConfig, PPOTrainer
from integrations.drone_mujoco.rl.x2_gate_env import stage_config


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["A", "B", "scratch"], required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--init", default=None, help="checkpoint to start from (stage B)")
    ap.add_argument("--save-every", type=int, default=5_000_000)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--k-prog", type=float, default=None, help="override the progress reward coefficient")
    ap.add_argument("--wait-for-init", type=float, default=0.0, help="seconds to wait for --init to appear")
    args = ap.parse_args(argv)

    if args.stage == "B" and not args.init:
        ap.error("stage B needs --init (a stage A checkpoint)")
    if args.init and args.wait_for_init > 0:
        t0 = time.time()
        while not os.path.exists(args.init):
            if time.time() - t0 > args.wait_for_init:
                raise SystemExit(f"timeout: {args.init} did not appear")
            time.sleep(10)
    overrides = {} if args.k_prog is None else {"k_prog": args.k_prog}
    env_cfg = stage_config("nominal" if args.stage == "A" else "randomized", **overrides)
    cfg = PPOConfig(
        total_steps=args.steps,
        n_workers=args.workers,
        envs_per_worker=args.envs,
        horizon=args.horizon,
        seed=args.seed,
        save_every_steps=args.save_every,
    )
    os.makedirs(args.run_dir, exist_ok=True)
    meta = {
        "stage": args.stage,
        "seed": args.seed,
        "init": args.init,
        "ppo": cfg.__dict__,
        "env": env_cfg.to_dict(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "start_unix": time.time(),
    }
    with open(os.path.join(args.run_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    trainer = PPOTrainer(env_cfg, cfg, args.run_dir, init_from=args.init)
    t0 = time.time()
    trainer.train()
    meta["wall_s"] = round(time.time() - t0, 1)
    meta["steps_done"] = trainer.steps_done
    with open(os.path.join(args.run_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)


if __name__ == "__main__":
    main()
