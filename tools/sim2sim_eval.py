"""Sim-to-sim check: run a MuJoCo Playground policy in plain (CPU) MuJoCo.

Training simulates with MuJoCo Warp on the GPU. This script builds the same
task with the C MuJoCo backend (impl="cpp") on the CPU, loads the trained
actor and counts successes. A policy that only works in the training simulator
fails here first, before it meets the real arm.

Usage (from the repository root, no GPU necessary):
  third_party/mujoco_playground/.venv/bin/python tools/sim2sim_eval.py \
      --env SO101PickCube \
      --run /data/dust/user/oezkanay/rslrl_logs/SO101PickCube/seed0_25764966 \
      --episodes 20

Output: one line for each episode and RUN/sim2sim_cpp.json with success_rate.
"""

import argparse
import copy
import dataclasses
import json
import pathlib
import time

import torch

from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoint_lib
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper
from rsl_rl import runners


def build(env_name: str, impl: str, device: str):
    """Returns (wrapped env, runner config) for one world."""
    entry = env_registry.get(env_name)
    runner_cfg = copy.deepcopy(entry.runner_cfg)
    runner_cfg.nworld = 1
    env = entry.env_builder(nworld=1, device=device, impl=impl)
    wrapped = vecenv_wrapper.RslRlVecEnvWrapper(env, cfg=runner_cfg.vecenv_wrapper_cfg)
    return wrapped, runner_cfg


def load_actor(wrapped, runner_cfg, run: pathlib.Path, device: str):
    """Returns (actor, checkpoint path). The critic is not loaded."""
    runner = runners.OnPolicyRunner(wrapped, dataclasses.asdict(runner_cfg), device=device)
    path = str(run)
    if run.is_dir():
        path = checkpoint_lib.get_latest_checkpoint(path)
        if path is None:
            raise FileNotFoundError(f"no model_*.pt in {run}")
    runner.load(path, load_cfg={"actor": True}, map_location=device)
    return runner.get_inference_policy(device=device), path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--env", default="SO101PickCube")
    parser.add_argument("--run", type=pathlib.Path, required=True, help="run directory or model_N.pt")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--impl", default="cpp", choices=["cpp", "warp"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    wrapped, runner_cfg = build(args.env, args.impl, args.device)
    actor, ckpt = load_actor(wrapped, runner_cfg, args.run, args.device)
    print(f"[sim2sim] env={args.env} impl={args.impl} device={args.device} checkpoint={ckpt}")

    obs, _ = wrapped.reset()
    results, steps, start = [], 0, time.time()
    while len(results) < args.episodes:
        with torch.inference_mode():
            action = actor(obs)
        obs, _, dones, extras = wrapped.step(action)
        steps += 1
        if bool(dones.any()):
            metrics = {k.split("/", 1)[1]: float(v.float().mean())
                       for k, v in extras["log"].items() if k.startswith("Metrics/")}
            metrics["steps"] = steps
            results.append(metrics)
            print(f"[sim2sim] episode {len(results):3d}  steps={steps:4d}  " +
                  "  ".join(f"{k}={v:.2f}" for k, v in metrics.items() if k != "steps"))
            steps = 0
    wrapped.close()

    rate = sum(r.get("success", 0.0) for r in results) / len(results)
    summary = {
        "env": args.env, "impl": args.impl, "checkpoint": ckpt, "episodes": len(results),
        "success_rate": rate, "seconds": round(time.time() - start, 1), "per_episode": results,
    }
    out_dir = args.run if args.run.is_dir() else args.run.parent
    out = out_dir / f"sim2sim_{args.impl}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"[sim2sim] success_rate={rate:.3f} over {len(results)} episodes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
