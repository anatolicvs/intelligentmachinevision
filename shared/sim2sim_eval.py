"""Sim-to-sim check: run a MuJoCo Playground policy in plain (CPU) MuJoCo.

Training simulates with MuJoCo Warp on the GPU. This script builds the same
task with the C MuJoCo backend (impl="cpp") on the CPU, loads the trained
actor and counts successes. A policy that only works in the training simulator
fails here first, before it meets the real arm.

Usage (from the repository root, no GPU necessary):
  third_party/mujoco_playground/.venv/bin/python shared/sim2sim_eval.py \
      --env SO101PickCube \
      --run ~/rslrl_logs/SO101PickCube/seed0_25764966 \
      --episodes 20

Output: one line for each episode and RUN/sim2sim_cpp.json with success_rate.

Robustness options (cpp backend only). They change one physical factor after
the task is built, as in the PiHand robustness test (arXiv 2610.31299, appendix
"Robustness to Physical Perturbations"):
  --mass-scale K        mass and inertia of each free body (the cube) times K
  --friction-scale K    sliding friction of all geoms times K
  --action-noise-deg S  Gaussian noise, S degrees, on each commanded joint target
                        (SO101PickCube only: its action is an offset from a fixed pose)
  --tag NAME            the output file is RUN/sim2sim_cpp_NAME.json
"""

import argparse
import copy
import dataclasses
import inspect
import json
import pathlib
import math
import sys
import time

import mujoco
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import playground_compat  # noqa: E402

playground_compat.apply()  # field names of the pinned mujoco_warp; see shared/playground_compat.py

from mujoco_playground._src.rl import env_registry  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoint_lib  # noqa: E402
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # noqa: E402
from reaf.simulation.torch import flat_scene  # noqa: E402
from rsl_rl import runners  # noqa: E402


def build(env_name: str, impl: str, device: str):
    """Returns (wrapped env, runner config) for one world."""
    entry = env_registry.get(env_name)
    runner_cfg = copy.deepcopy(entry.runner_cfg)
    runner_cfg.nworld = 1
    # The registry builder does not pass `impl` to the config function. A task
    # with a camera needs it there: the cpp backend uses a different camera device.
    takes_impl = "impl" in inspect.signature(entry.env_cfg_fn).parameters
    env_cfg = entry.env_cfg_fn(impl=impl) if takes_impl else entry.env_cfg_fn()
    env_cfg.sim.nworld = 1
    env_cfg.sim.xpu_device = device
    env_cfg.sim.impl = impl
    env = flat_scene.build_env(env_cfg)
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


def perturb(wrapped, mass_scale: float, friction_scale: float) -> dict:
    """Scales the mass of the free bodies and the sliding friction of all geoms."""
    sim = wrapped.env._device_layer._simulator
    models = {id(m): m for m in (sim.mj_model, getattr(sim, "_model", None)) if isinstance(m, mujoco.MjModel)}
    report = {}
    for m in models.values():
        free = [int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        for b in free:
            m.body_mass[b] *= mass_scale
            m.body_inertia[b] *= mass_scale
        m.geom_friction[:, 0] *= friction_scale
        # Recompute the constants that depend on mass (inverse weights, subtree mass).
        # Stale values make the contact solver unstable.
        mujoco.mj_setConst(m, mujoco.MjData(m))
        report = {"free_body_mass_kg": [float(m.body_mass[b]) for b in free],
                  "mean_sliding_friction": float(m.geom_friction[:, 0].mean())}
    return report


def action_noise_scale(env_name: str, noise_deg: float, device: str):
    """Returns the noise standard deviation in action units for each joint."""
    if noise_deg == 0.0:
        return None
    if env_name != "SO101PickCube":
        raise SystemExit("--action-noise-deg supports SO101PickCube only")
    from mujoco_playground.robots.so101.real import constant as real_constant
    from mujoco_playground.robots.so101.sim import constant as sim_constant
    # The task maps the action to a joint target: target = hover + scale * action
    # (pick_cube/so101/task.py:124-136). Noise in rad on the target is noise / scale on the action.
    kp = [sim_constant.STIFFNESS[j] for j in real_constant.JOINTS]
    scale = [12.5 * sim_constant.FORCERANGE / k for k in kp[:5]] + [25.0 * sim_constant.FORCERANGE / kp[5]]
    return torch.tensor([math.radians(noise_deg) / s for s in scale], device=device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--env", default="SO101PickCube")
    parser.add_argument("--run", type=pathlib.Path, required=True, help="run directory or model_N.pt")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--impl", default="cpp", choices=["cpp", "warp"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mass-scale", type=float, default=1.0)
    parser.add_argument("--friction-scale", type=float, default=1.0)
    parser.add_argument("--action-noise-deg", type=float, default=0.0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    wrapped, runner_cfg = build(args.env, args.impl, args.device)
    actor, ckpt = load_actor(wrapped, runner_cfg, args.run, args.device)
    print(f"[sim2sim] env={args.env} impl={args.impl} device={args.device} checkpoint={ckpt}")

    obs, _ = wrapped.reset()
    perturbed = (args.mass_scale, args.friction_scale) != (1.0, 1.0)
    if perturbed and args.impl != "cpp":
        raise SystemExit("--mass-scale and --friction-scale need --impl cpp")
    physics = perturb(wrapped, args.mass_scale, args.friction_scale) if args.impl == "cpp" else {}
    noise = action_noise_scale(args.env, args.action_noise_deg, args.device)
    print(f"[sim2sim] mass x{args.mass_scale} friction x{args.friction_scale} "
          f"action noise {args.action_noise_deg} deg  {physics}")
    results, steps, start = [], 0, time.time()
    while len(results) < args.episodes:
        with torch.inference_mode():
            action = actor(obs)
            if noise is not None:
                action = action + noise * torch.randn_like(action)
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
    if args.impl == "cpp":
        physics["at_end"] = perturb(wrapped, 1.0, 1.0)  # read back: the change must persist over resets
    wrapped.close()

    rate = sum(r.get("success", 0.0) for r in results) / len(results)
    summary = {
        "env": args.env, "impl": args.impl, "checkpoint": ckpt, "episodes": len(results),
        "success_rate": rate, "seconds": round(time.time() - start, 1),
        "mass_scale": args.mass_scale, "friction_scale": args.friction_scale,
        "action_noise_deg": args.action_noise_deg, "seed": args.seed, "physics": physics,
        "per_episode": results,
    }
    out_dir = args.run if args.run.is_dir() else args.run.parent
    out = out_dir / (f"sim2sim_{args.impl}_{args.tag}.json" if args.tag else f"sim2sim_{args.impl}.json")
    out.write_text(json.dumps(summary, indent=2))
    print(f"[sim2sim] success_rate={rate:.3f} over {len(results)} episodes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
