"""Stretch lesson S1: the part that runs inside the Isaac Lab 3.0 venv of integrations/rp1/ (ours).

The Slurm script slurms/physical_ai_cartpole.sh calls this file with the venv Python. It needs Isaac Lab 3.0.0,
isaaclab_newton, rsl_rl, torch and tensorboard. It never runs in a pixi environment of the repository.

Commands
  asset    --usd-out FILE                    write our wrapper layer around Newton's cartpole_single_pendulum.usda
  report   --run DIR --out FILE              TensorBoard scalars of one training run -> JSON
  evaluate --checkpoint FILE --usd FILE ...  roll out the trained policy, a zero action and a random action in the
                                             real Isaac-Cartpole environment; write every transition (.npz) and a
                                             summary (.json); export the actor weights for the NumPy replay
  probe    --usd FILE --out FILE             CPU only: the cartpole asset in Newton (masses, centres of mass,
                                             inertia, joint axes) and one Featherstone step, for the oracle test

Why a wrapper layer: Isaac Lab references a USD file through its default prim. The Newton file names the default
prim "cartPole", but its root prim is "cartpole", so the reference would compose nothing. Our layer references the
prim </cartpole> by its path and changes no byte of the Newton file.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pathlib
import sys
import time

TASK = "Isaac-Cartpole"
AGENT_ENTRY = "rsl_rl_cfg_entry_point"
SOURCE_ASSET = "cartpole_single_pendulum.usda"     # in the newton wheel: newton/examples/assets/
STATE_NAMES = ("x", "theta", "x_dot", "theta_dot")  # joint order of the asset: slider_to_cart, cart_to_pole
TAGS = (
    "Train/mean_reward", "Train/mean_episode_length", "Policy/mean_std", "Perf/total_fps",
    "Perf/collection time", "Perf/learning_time", "Loss/value", "Loss/surrogate", "Loss/entropy",
    "Episode_Reward/alive", "Episode_Reward/terminating", "Episode_Reward/pole_pos", "Episode_Reward/cart_vel",
    "Episode_Reward/pole_vel", "Episode_Termination/time_out", "Episode_Termination/cart_out_of_bounds",
)

WRAPPER = """#usda 1.0
(
    defaultPrim = "cartpole"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
)

# Written by physical_ai/lessonS1_isaaclab_cartpole/isaaclab_side.py (ours). It references the root prim of
# the Newton example asset by its path, because that file names a default prim that does not exist.
def Xform "cartpole" (
    prepend references = @{source}@</cartpole>
)
{{
}}
"""


def sha256(path: str | os.PathLike) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def source_asset() -> pathlib.Path:
    import newton.examples
    return pathlib.Path(newton.examples.get_asset(SOURCE_ASSET))


def cmd_asset(args: argparse.Namespace) -> dict:
    src = source_asset()
    out = pathlib.Path(args.usd_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(WRAPPER.format(source=src), encoding="utf-8")
    from pxr import Usd
    stage = Usd.Stage.Open(str(out))
    prims = [str(p.GetPath()) for p in stage.Traverse()]
    return {"wrapper": str(out), "source": str(src), "source_sha256": sha256(src), "prims": prims,
            "default_prim_of_source": Usd.Stage.Open(str(src)).GetRootLayer().defaultPrim}


# ----------------------------------------------------------------------------------------------- report


def read_scalars(run: pathlib.Path) -> dict[str, dict[str, list]]:
    """Tag -> {"step": [...], "value": [...]} from the TensorBoard event files of one run directory."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    files = sorted(glob.glob(str(run / "events.out.tfevents.*")))
    if not files:
        raise FileNotFoundError(f"no TensorBoard event file in {run}")
    out: dict[str, dict[str, list]] = {}
    for path in files:
        acc = EventAccumulator(path, size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags()["scalars"]:
            if tag in TAGS:
                rows = acc.Scalars(tag)
                out.setdefault(tag, {"step": [], "value": []})
                out[tag]["step"] += [int(r.step) for r in rows]
                out[tag]["value"] += [float(r.value) for r in rows]
    return out


def load_yaml(path: pathlib.Path) -> dict:
    """A params/*.yaml file of Isaac Lab. A safe loader that reads Python tags (tuples, objects) as plain data."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def plain(loader, _suffix, node):
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        return loader.construct_scalar(node)

    Loader.add_multi_constructor("tag:yaml.org,2002:python/", plain)
    Loader.add_multi_constructor("!", plain)
    return yaml.load(path.read_text(encoding="utf-8"), Loader=Loader) or {}


def cmd_report(args: argparse.Namespace) -> dict:
    run = pathlib.Path(args.run)
    scalars = read_scalars(run)
    agent = {}
    params = run / "params" / "agent.yaml"
    if params.is_file():
        cfg = load_yaml(params)
        agent = {k: cfg.get(k) for k in ("num_steps_per_env", "max_iterations", "seed", "experiment_name")}
        agent["algorithm"] = {k: cfg.get("algorithm", {}).get(k) for k in (
            "learning_rate", "gamma", "lam", "clip_param", "entropy_coef", "num_learning_epochs",
            "num_mini_batches", "desired_kl", "schedule")}
    env = {}
    params = run / "params" / "env.yaml"
    if params.is_file():
        cfg = load_yaml(params)
        env = {"num_envs": cfg.get("scene", {}).get("num_envs"), "decimation": cfg.get("decimation"),
               "episode_length_s": cfg.get("episode_length_s"), "dt": cfg.get("sim", {}).get("dt"),
               "usd_path": cfg.get("scene", {}).get("robot", {}).get("spawn", {}).get("usd_path"),
               "ground": cfg.get("scene", {}).get("ground")}
    return {"run": str(run), "checkpoints": sorted(p.name for p in run.glob("model_*.pt")),
            "agent": agent, "env": env, "scalars": scalars}


# ----------------------------------------------------------------------------------------------- evaluate


def make_env(usd: str, num_envs: int, seed: int, device: str):
    """The training environment of Isaac-Cartpole with our two overrides; launched without Kit."""
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    import isaaclab_tasks  # noqa: F401  (registers the tasks)
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    launcher_args = parser.parse_args(["--viz", "none", "--device", device])
    env_cfg, agent_cfg = resolve_task_config(
        TASK, AGENT_ENTRY, overrides=[f"env.scene.robot.spawn.usd_path={usd}", "env.scene.ground=None"])
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = device
    env_cfg.seed = seed
    env_cfg.compute_final_obs = True          # the state before each automatic reset
    return env_cfg, agent_cfg, launcher_args, launch_simulation


def export_actor(policy, n_check: int, seed: int) -> dict:
    """Weights of the deterministic actor as plain arrays, and a check of a NumPy forward pass against torch."""
    import numpy as np
    import torch
    jit = policy.as_jit().to("cpu").eval()
    weights, layers = {}, []
    for i, module in enumerate(jit.mlp):
        if isinstance(module, torch.nn.Linear):
            weights[f"W{len(layers)}"] = module.weight.detach().numpy().astype(np.float64)
            weights[f"b{len(layers)}"] = module.bias.detach().numpy().astype(np.float64)
            layers.append("linear")
        elif isinstance(module, torch.nn.ELU):
            layers.append(f"elu:{module.alpha}")
        else:
            layers.append(type(module).__name__)
    normalizer = type(jit.obs_normalizer).__name__
    gen = torch.Generator().manual_seed(seed)
    probe = (torch.rand((n_check, 4), generator=gen) * 2 - 1) * torch.tensor([2.0, 1.0, 2.0, 3.0])
    with torch.no_grad():
        expected = jit(probe).numpy().astype(np.float64)
    weights["probe_obs"] = probe.numpy().astype(np.float64)
    weights["probe_action"] = expected
    return {"weights": weights, "layers": layers, "normalizer": normalizer}


def rollout(base, act_fn, steps: int):
    """Run `steps` control steps from the current state of every environment and record each transition.

    Returns arrays (steps, N, ...): pre-step state, action, post-step state (the state before an automatic reset
    where one happened), per-term step rewards of Isaac Lab's reward manager (weights applied, not dt-scaled),
    terminated and time-out flags, and Isaac Lab's logged Episode_Reward values at each reset step.
    """
    import torch
    n = base.num_envs
    rm = base.reward_manager
    pre = torch.zeros((steps, n, 4), device=base.device)
    post = torch.zeros_like(pre)
    act = torch.zeros((steps, n), device=base.device)
    terms = torch.zeros((steps, n, len(rm.active_terms)), device=base.device)
    term = torch.zeros((steps, n), dtype=torch.bool, device=base.device)
    tout = torch.zeros_like(term)
    logs = []
    obs = base.obs_buf["policy"].clone()
    for k in range(steps):
        a = act_fn(obs)
        pre[k] = obs
        act[k] = a[:, 0]
        obs_dict, _, terminated, truncated, extras = base.step(a)
        terms[k] = rm._step_reward
        term[k] = terminated
        tout[k] = truncated
        now = obs_dict["policy"].clone()
        done = terminated | truncated
        if bool(done.any()):
            final = extras["final_obs"]["policy"]
            post[k] = torch.where(done[:, None], final, now)
            logs.append({"step": k, "n_reset": int(done.sum()),
                         **{key: float(v) for key, v in extras.get("log", {}).items() if key.startswith("Episode_")}})
        else:
            post[k] = now
        obs = now
    return pre, act, post, terms, term, tout, logs, list(rm.active_terms)


def summarize(pre, term, tout, step_dt: float) -> dict:
    """First-episode statistics of each environment, from the recorded arrays (torch, on any device)."""
    import torch
    steps, n = term.shape
    done = term | tout
    first = torch.where(done.any(0), done.float().argmax(0), torch.full((n,), steps, device=done.device))
    k = torch.arange(steps, device=done.device)[:, None]
    inside = k <= first[None, :]                       # steps of the first episode of each environment
    theta = pre[:, :, 1].abs()
    x = pre[:, :, 0].abs()
    settled = inside & (k >= int(round(1.0 / step_dt)))
    timed_out = tout[first.clamp(max=steps - 1), torch.arange(n, device=done.device)] & (first < steps)
    return {
        "episodes": n,
        "time_out": int(timed_out.sum()),
        "terminated": int(term.any(0).sum()),
        "first_episode_steps_mean": float(torch.where(first < steps, first + 1, first).float().mean()),
        "max_abs_theta_rad": float(theta[inside].max()),
        "max_abs_theta_after_1s_rad": float(theta[settled].max()) if bool(settled.any()) else None,
        "max_abs_x_m": float(x[inside].max()),
    }


def cmd_evaluate(args: argparse.Namespace) -> dict:
    import numpy as np
    import torch
    from isaaclab_rl.rsl_rl import (RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner,
                                    handle_deprecated_rsl_rl_cfg)
    from tensordict import TensorDict
    import gymnasium as gym

    env_cfg, agent_cfg, launcher_args, launch_simulation = make_env(args.usd, args.num_envs, args.seed, args.device)
    t0 = time.time()
    result: dict = {"task": TASK, "checkpoint": args.checkpoint, "num_envs": args.num_envs, "seed": args.seed,
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    with launch_simulation(env_cfg, launcher_args):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        env = RslRlVecEnvWrapper(gym.make(TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        base = env.unwrapped
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args.checkpoint, map_location=args.device)
        policy = runner.get_inference_policy(device=base.device)
        steps = int(base.max_episode_length)
        result.update(step_dt=float(base.step_dt), physics_dt=float(base.physics_dt),
                      decimation=int(env_cfg.decimation), max_episode_length=steps,
                      max_episode_length_s=float(base.max_episode_length_s),
                      joint_names=list(base.scene["robot"].joint_names),
                      setup_s=round(time.time() - t0, 1))
        gen = torch.Generator(device=base.device).manual_seed(args.seed)
        agents = {
            "policy": lambda o: policy(TensorDict({"policy": o}, batch_size=[o.shape[0]])).detach(),
            "zero": lambda o: torch.zeros((o.shape[0], 1), device=o.device),
            "random": lambda o: torch.rand((o.shape[0], 1), generator=gen, device=o.device) * 2 - 1,
        }
        arrays: dict[str, np.ndarray] = {}
        for name, fn in agents.items():
            base.reset(seed=args.seed)
            t1 = time.time()
            with torch.no_grad():
                pre, act, post, terms, term, tout, logs, names = rollout(base, fn, steps)
            torch.cuda.synchronize()
            stats = summarize(pre, term, tout, float(base.step_dt))
            stats["rollout_s"] = round(time.time() - t1, 2)
            stats["max_abs_force_n"] = float(act.abs().max()) * float(env_cfg.actions.joint_effort.scale)
            stats["reset_logs"] = logs
            result[name] = stats
            result["reward_terms"] = names
            keep = slice(None) if name == "policy" else slice(0, args.keep_baseline)
            for key, value in (("pre", pre), ("action", act), ("post", post), ("step_reward", terms),
                               ("terminated", term), ("time_out", tout)):
                arrays[f"{name}_{key}"] = value[:, keep].cpu().numpy()
        actor = export_actor(policy, 256, args.seed)
        result["actor"] = {"layers": actor["layers"], "normalizer": actor["normalizer"]}
        for key, value in actor["weights"].items():
            arrays[f"actor_{key}"] = value
        result["weights"] = {"cart_damping": float(env_cfg.scene.robot.actuators["cart_actuator"].damping),
                             "effort_limit": float(env_cfg.scene.robot.actuators["cart_actuator"].joint_effort_limit),
                             "action_scale": float(env_cfg.actions.joint_effort.scale),
                             **{n: float(getattr(env_cfg.rewards, n).weight) for n in result["reward_terms"]}}
        env.close()
    out = pathlib.Path(args.out_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    result["npz"] = str(out)
    result["npz_sha256"] = sha256(out)
    result["total_s"] = round(time.time() - t0, 1)
    return result


# ----------------------------------------------------------------------------------------------- probe (CPU)


def cmd_probe(args: argparse.Namespace) -> dict:
    """The asset as Newton reads it, and accelerations from one tiny Featherstone step (CPU, float32)."""
    import numpy as np
    import warp as wp
    import newton
    wp.config.log_level = wp.LOG_WARNING if hasattr(wp, "LOG_WARNING") else None
    builder = newton.ModelBuilder()
    builder.add_usd(args.usd)
    model = builder.finalize(device="cpu")
    out = {
        "newton": newton.__version__,
        "body_mass": model.body_mass.numpy().tolist(),
        "body_com": model.body_com.numpy().tolist(),
        "body_inertia": model.body_inertia.numpy().tolist(),
        "joint_type": model.joint_type.numpy().tolist(),
        "joint_axis": model.joint_axis.numpy().tolist(),
        "joint_X_p": model.joint_X_p.numpy().tolist(),
        "gravity": np.asarray(model.gravity.numpy()).reshape(-1).tolist(),
    }
    states = json.loads(args.states)
    h = float(args.h)
    accel = []
    solver = newton.solvers.SolverFeatherstone(model)
    for q, qd, f in states:
        s0, s1 = model.state(), model.state()
        control = model.control()
        s0.joint_q.assign(np.asarray(q, dtype=np.float32))
        s0.joint_qd.assign(np.asarray(qd, dtype=np.float32))
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        control.joint_f.assign(np.asarray([f, 0.0], dtype=np.float32))
        solver.step(s0, s1, control, None, h)
        accel.append(((s1.joint_qd.numpy() - np.asarray(qd)) / h).tolist())
    out["states"] = states
    out["h"] = h
    out["accel"] = accel
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("asset")
    p.add_argument("--usd-out", required=True, help="the wrapper layer to write")
    p.add_argument("--out", default="-", help="the JSON summary; - prints it")
    p = sub.add_parser("report")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--usd", required=True)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--keep-baseline", type=int, default=256, help="environments of each baseline kept in the npz")
    p.add_argument("--out-npz", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--usd", required=True)
    p.add_argument("--states", required=True, help="JSON list of [q, qd, cart force]")
    p.add_argument("--h", default="1e-2")
    p.add_argument("--out", default="-")
    args = parser.parse_args(argv)
    result = {"asset": cmd_asset, "report": cmd_report, "evaluate": cmd_evaluate, "probe": cmd_probe}[args.cmd](args)
    text = json.dumps(result, indent=1)
    if getattr(args, "out", "-") in ("-", None):
        print(json.dumps(result))
    else:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"[isaaclab_side] {args.cmd}: wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
