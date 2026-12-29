"""Train the G1 walking policy with Brax PPO on one GPU and log to TensorBoard.

Run in the g1loco environment (real2sim2real/envs/g1loco.sh), from the repository root:

  python -m real2sim2real.robots.g1_loco.train --run-dir RUN --seed 0 --num-timesteps 300000000

The PPO settings start from the tuned G1 joystick config of MuJoCo Playground
(rss2025/mujoco_playground/config/locomotion_params.py, Apache-2.0): network sizes (512, 256, 128),
asymmetric critic on the privileged state, clipping 0.2, entropy cost 0.005, discount 0.97.
Outputs in RUN: params/params_<step>.pkl at each evaluation, params.pkl, progress.jsonl,
config.json, train_summary.json, then the ONNX export (export.py) and the file COMPLETE.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import time
from pathlib import Path

import jax

if not hasattr(jax, "device_put_replicated"):
    # JAX 0.10 removed the public name; Brax 0.14.2 PPO still calls it. Re-expose the JAX function itself.
    from jax._src.api import device_put_replicated as _device_put_replicated
    jax.device_put_replicated = _device_put_replicated

from brax.io import model as brax_model  # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks  # noqa: E402
from brax.training.agents.ppo import train as ppo  # noqa: E402
from mujoco_playground._src import wrapper  # noqa: E402
from mujoco_playground.config import locomotion_params  # noqa: E402

from . import env as E  # noqa: E402
from . import export as X  # noqa: E402

LESSON = "real2sim2real_g1_loco"


def ppo_config(num_timesteps: int, num_envs: int, num_evals: int, episode_length: int):
    p = locomotion_params.brax_ppo_config("G1JoystickFlatTerrain")
    p.num_timesteps = num_timesteps
    p.num_evals = num_evals
    p.episode_length = episode_length
    p.num_envs = num_envs
    p.batch_size = num_envs // p.num_minibatches   # one rollout of all environments fills the minibatches, as upstream (8192 = 256 x 32)
    return p


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-timesteps", type=int, default=300_000_000)
    ap.add_argument("--num-envs", type=int, default=8192)
    ap.add_argument("--num-evals", type=int, default=21)
    ap.add_argument("--impl", default="jax", choices=["jax", "warp"])
    ap.add_argument("--domain-randomization", type=int, default=1)
    ap.add_argument("--tb-dir", default=None, help="default $TENSORBOARD_ROOT/real2sim2real_g1_loco/<run name>")
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args(argv)

    run = Path(a.run_dir)
    (run / "params").mkdir(parents=True, exist_ok=True)
    tb_root = Path(os.environ.get("TENSORBOARD_ROOT", run / "tb"))
    tb_dir = a.tb_dir or str(tb_root / LESSON / f"{run.parent.name}_{run.name}")
    env_cfg = E.default_config()
    overrides = {"impl": a.impl}
    if a.impl == "warp":
        overrides["naconmax"] = 16 * a.num_envs
    env = E.G1LocoEnv(env_cfg, overrides)
    eval_env = E.G1LocoEnv(E.default_config(), overrides)
    p = ppo_config(a.num_timesteps, a.num_envs, a.num_evals, env_cfg.episode_length)
    net = dict(p.network_factory)
    params = {k: v for k, v in p.items() if k != "network_factory"}
    num_eval_envs = params.pop("num_eval_envs", 128)
    randomization_fn = None
    if a.domain_randomization:
        randomization_fn = functools.partial(E.domain_randomize, nbody=env.mj_model.nbody,
                                             torso_id=env.mj_model.body("torso_link").id, n_body_dof=env.mj_model.nv)
    cfg = {"env": env_cfg.to_dict(), "env_overrides": overrides, "ppo": {**params, "network_factory": net},
           "seed": a.seed, "domain_randomization": bool(a.domain_randomization), "tb_dir": tb_dir,
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "devices": [str(d) for d in jax.devices()]}
    (run / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print(json.dumps(cfg, indent=2, default=str), flush=True)

    try:
        from tensorboardX import SummaryWriter
        writer = SummaryWriter(tb_dir)
    except ImportError:
        writer = None
    t0 = time.monotonic()
    times = [t0]
    log = (run / "progress.jsonl").open("a")

    def progress(step, metrics):
        times.append(time.monotonic())
        scal = {}
        for k, v in metrics.items():
            try:
                scal[k] = float(v)
            except (TypeError, ValueError):
                pass
        if writer is not None:
            for k, v in scal.items():
                writer.add_scalar(k, v, step)
            writer.flush()
        rec = {"step": int(step), "wall_s": round(times[-1] - t0, 1), **scal}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[train] step {step} t {rec['wall_s']} s eval reward {scal.get('eval/episode_reward', float('nan')):.2f}"
              f" eval length {scal.get('eval/avg_episode_length', float('nan')):.0f}", flush=True)

    def save(step, make_policy, prm):
        brax_model.save_params(str(run / "params" / f"params_{int(step):012d}.pkl"), prm)

    make_inference_fn, prm, _ = ppo.train(
        environment=env, eval_env=eval_env, wrap_env_fn=wrapper.wrap_for_brax_training,
        network_factory=functools.partial(ppo_networks.make_ppo_networks, **net),
        randomization_fn=randomization_fn, num_eval_envs=num_eval_envs, seed=a.seed,
        progress_fn=progress, policy_params_fn=save, **params)
    brax_model.save_params(str(run / "params.pkl"), prm)
    summary = {"train_s": round(time.monotonic() - t0, 1),
               "jit_s": round(times[1] - times[0], 1) if len(times) > 1 else None}
    (run / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print("[train] done", summary, flush=True)
    log.close()
    if writer is not None:
        writer.close()
    if not a.no_export:
        X.export_run(run, params_file=run / "params.pkl")
    (run / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    main()
