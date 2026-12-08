"""A short LoRA fine-tune of pi0 with the training step of openpi itself.

Run it on a GPU node with the Python environment of openpi (slurms/openpi_lesson.sh does this):

    python -m integrations.openpi.finetune_probe --base-params DIR --assets DIR --dataset DIR \
        --scripts third_party/openpi/scripts --arm short_warmup --warmup 20 --out results/finetune_probe.json

The probe answers three questions with numbers: how much GPU memory does one LoRA step take, how long
is one step, and does the loss fall. It does not make a policy: it trains for some hundred steps on a
few hundred frames, and it saves no checkpoint.

What comes from openpi, unchanged: the config (model with LoRA, freeze filter, optimizer), the weight
loader, `init_train_state` and `train_step` of scripts/train.py, the data transforms, `compute_loss`.
What is ours: the frames come from a fixed list and not from the data loader of openpi, the batch is
small, and one arm shortens the warm-up of the learning rate. The loss is measured before and after
with the same noise and the same times, on the training frames and on frames that the run never saw.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import functools
import json
import os
import pathlib
import sys
import time

import numpy as np

from .real_model import (count_parameters, flatten, gpu_memory_mib, jax_memory_mib, load_frame, pick_frames,
                         read_jsonl)


def build_batches(config, assets: pathlib.Path, frames: list[dict]) -> dict:
    """The frames through the input transforms of the training config, stacked to one array for each key."""
    from openpi import transforms as _transforms
    from openpi.training import checkpoints as _checkpoints

    data_config = config.data.create(config.assets_dirs, config.model)
    norm_stats = _checkpoints.load_norm_stats(assets, data_config.asset_id)
    chain = _transforms.compose([
        *data_config.repack_transforms.inputs, *data_config.data_transforms.inputs,
        _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs])
    items = [chain({"image": f["image"], "wrist_image": f["wrist_image"], "state": f["state"],
                    "actions": f["actions"], "prompt": f["prompt"]}) for f in frames]

    def stack(values):
        if isinstance(values[0], dict):
            return {k: stack([v[k] for v in values]) for k in values[0]}
        return np.stack([np.asarray(v) for v in values])

    return stack(items)


def take(batch: dict, index: np.ndarray):
    """Rows `index` of a stacked batch as the pair that the training step of openpi expects."""
    import jax
    from openpi.models import model as _model

    part = jax.tree.map(lambda x: x[index], batch)
    actions = part.pop("actions")
    return _model.Observation.from_dict(part), actions


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="pi0_libero_low_mem_finetune")
    parser.add_argument("--base-params", required=True, type=pathlib.Path)
    parser.add_argument("--assets", required=True, type=pathlib.Path, help="folder with the normalization statistics")
    parser.add_argument("--dataset", required=True, type=pathlib.Path)
    parser.add_argument("--scripts", required=True, type=pathlib.Path, help="the scripts folder of openpi")
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--arm", default="short_warmup", help="name of this run in the result file")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--train-frames", type=int, default=256)
    parser.add_argument("--heldout-frames", type=int, default=32)
    parser.add_argument("--eval-keys", type=int, default=4, help="noise and time draws for each loss measurement")
    parser.add_argument("--warmup", type=int, default=-1, help="warm-up steps. -1: the schedule of the config")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    from openpi.training import config as _config
    from openpi.training import optimizer as _optimizer
    from openpi.training import sharding
    from openpi.training import weight_loaders

    sys.path.insert(0, str(args.scripts.resolve()))
    import train as upstream_train  # scripts/train.py of openpi

    started = time.time()
    config = _config.get_config(args.config)
    schedule = config.lr_schedule
    if args.warmup >= 0:
        schedule = _optimizer.CosineDecaySchedule(warmup_steps=args.warmup, peak_lr=schedule.peak_lr,
                                                  decay_steps=max(args.steps, args.warmup + 1),
                                                  decay_lr=schedule.peak_lr)  # constant after the warm-up
    config = dataclasses.replace(config, batch_size=args.batch, num_train_steps=args.steps, lr_schedule=schedule,
                                 weight_loader=weight_loaders.CheckpointWeightLoader(str(args.base_params)),
                                 wandb_enabled=False)
    horizon = config.model.action_horizon

    episodes = read_jsonl(args.dataset / "meta" / "episodes.jsonl")
    picks = pick_frames(episodes, args.train_frames + args.heldout_frames, horizon, args.seed + 100)
    order = np.random.default_rng(args.seed).permutation(len(picks))  # held-out frames come from other episodes
    picks = [picks[i] for i in order]
    frames = [load_frame(args.dataset, e, f, horizon) for e, f in picks]
    train = build_batches(config, args.assets, frames[: args.train_frames])
    heldout = build_batches(config, args.assets, frames[args.train_frames:])
    data_s = time.time() - started

    rng = jax.random.key(args.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    state, state_sharding = upstream_train.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    memory_after_load = gpu_memory_mib()
    jax_after_load = jax_memory_mib()
    trainable = count_parameters(flatten(state.params.filter(config.trainable_filter).to_pure_dict()))
    everything = count_parameters(flatten(state.params.to_pure_dict()))
    model_def = state.model_def

    step_fn = jax.jit(functools.partial(upstream_train.train_step, config),
                      in_shardings=(replicated, state_sharding, data_sharding),
                      out_shardings=(state_sharding, replicated), donate_argnums=(1,))

    @jax.jit
    def fixed_loss(params, key, observation, actions):
        model = nnx.merge(model_def, params)
        model.eval()
        return jnp.mean(model.compute_loss(key, observation, actions, train=False))

    eval_keys = [jax.random.key(1000 + i) for i in range(args.eval_keys)]
    eval_rows = np.arange(min(args.heldout_frames, 16))

    def measure(current) -> dict:
        out = {}
        for name, data in (("train_frames", train), ("heldout_frames", heldout)):
            observation, actions = take(data, eval_rows)
            out[name] = float(np.mean([float(fixed_loss(current.params, k, observation, actions)) for k in eval_keys]))
        return out

    lr_of = schedule.create()
    curve = [{"step": 0, **measure(state)}]
    print(f"[finetune_probe] {args.arm}: loss before {curve[0]}", flush=True)
    sampler = np.random.default_rng(args.seed + 1)
    losses, grad_norms, step_s, lrs = [], [], [], []
    for step in range(args.steps):
        rows = np.sort(sampler.choice(args.train_frames, size=args.batch, replace=False))
        batch = take(train, rows)
        tick = time.perf_counter()
        with sharding.set_mesh(mesh):
            state, info = step_fn(train_rng, state, batch)
        loss = float(info["loss"])  # waits for the step
        step_s.append(time.perf_counter() - tick)
        losses.append(loss)
        grad_norms.append(float(info["grad_norm"]))
        lrs.append(float(lr_of(step)))
        if (step + 1) % max(args.steps // 4, 1) == 0:
            curve.append({"step": step + 1, **measure(state)})
            print(f"[finetune_probe] {args.arm}: step {step + 1}, {curve[-1]}, train loss {loss:.4f}", flush=True)
    memory_after_training = gpu_memory_mib()

    tenth = max(args.steps // 10, 1)
    arm = {
        "warmup_steps": schedule.warmup_steps, "peak_lr": schedule.peak_lr, "lr_first_step": lrs[0],
        "lr_last_step": lrs[-1],
        "steps": args.steps, "batch_size": args.batch, "train_frames": args.train_frames,
        "heldout_frames": int(eval_rows.size), "eval_draws": args.eval_keys,
        "fixed_loss_curve": curve,
        "train_loss_first_tenth_mean": float(np.mean(losses[:tenth])),
        "train_loss_last_tenth_mean": float(np.mean(losses[-tenth:])),
        "train_loss": [round(v, 5) for v in losses],
        "grad_norm_median": float(np.median(grad_norms)),
        "first_step_s_with_compile": step_s[0],
        "step_s_median": float(np.median(step_s[1:])), "step_s_p90": float(np.percentile(step_s[1:], 90)),
        "gpu_memory_after_load_mib": memory_after_load, "gpu_memory_after_training_mib": memory_after_training,
        "jax_memory_after_load": jax_after_load, "jax_memory_after_training": jax_memory_mib(),
        "data_preparation_s": data_s, "wall_s": time.time() - started,
    }
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    results["meta"] = {
        "config": args.config, "base_weights": args.base_params.parent.name, "dataset": "physical-intelligence/libero",
        "openpi_commit": os.environ.get("OPENPI_COMMIT", "unknown"), "jax": jax.__version__,
        "gpu": os.environ.get("IMV_GPU_NAME", "unknown"), "node": os.environ.get("IMV_NODE_ALIAS", "node-unknown"),
        "slurm_job": os.environ.get("SLURM_JOB_ID", "none"), "date": datetime.date.today().isoformat(),
        "seed": args.seed, "action_horizon": horizon,
        "optimizer": type(config.optimizer).__name__, "ema_decay": config.ema_decay,
        "config_schedule": dataclasses.asdict(_config.get_config(args.config).lr_schedule),
        "config_batch_size": _config.get_config(args.config).batch_size,
        "config_num_train_steps": _config.get_config(args.config).num_train_steps,
        "parameters_all": everything, "parameters_trainable": trainable,
    }
    results.setdefault("arms", {})[args.arm] = arm
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"[finetune_probe] {args.arm}: wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
