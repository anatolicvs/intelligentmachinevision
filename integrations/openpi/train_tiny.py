"""Train the small model on the toy task and repeat the experiments of the real model on it.

Run from the repository root. It uses one CPU thread and needs about 8 minutes (`--threads 4` is faster):

    pixi run --frozen -e pora python -m integrations.openpi.train_tiny

It writes integrations/openpi/results/tiny_pi.json. It saves no weights: a run with the same seed
gives the same model again.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from fundamentals.flow_matching import kv_cache as fm_cache

from . import toy_task
from .tiny_pi import TinyPi, TinyPiConfig, count_parameters, sample_time

RESULTS = pathlib.Path(__file__).resolve().parent / "results"
STEP_COUNTS = (1, 2, 3, 5, 10, 20, 50)
TIMES = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.999)


def tensors(inputs: dict) -> dict:
    return {k: torch.as_tensor(v) for k, v in inputs.items() if k != "count"}


def train(steps: int, batch: int, seed: int, log=print) -> tuple[TinyPi, toy_task.ActionStats, dict]:
    """Flow-matching training with the time draw of pi0. Returns the model, the action statistics and a record."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    stats = toy_task.fit_stats(np.random.default_rng(seed + 1))
    model = TinyPi(TinyPiConfig(vocab=len(toy_task.VOCAB), max_prompt=toy_task.MAX_PROMPT, horizon=toy_task.HORIZON,
                                image_size=toy_task.IMAGE_SIZE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, total_steps=steps, pct_start=0.05)
    losses, started = [], time.perf_counter()
    for step in range(steps):
        scene = toy_task.scenes(batch, rng)
        obs = tensors(toy_task.model_inputs(scene))
        actions = torch.as_tensor(stats.normalize(scene["actions"]), dtype=torch.float32)
        noise = torch.as_tensor(rng.standard_normal(actions.shape), dtype=torch.float32)
        loss = model.compute_loss(obs, actions, noise, sample_time(batch, rng)).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        losses.append(float(loss.detach()))
        if (step + 1) % max(steps // 5, 1) == 0:
            log(f"[train_tiny] step {step + 1}: loss {np.mean(losses[-100:]):.4f}")
    model.eval()
    tenth = max(steps // 10, 1)
    record = {"steps": steps, "batch_size": batch, "seed": seed, "seconds": time.perf_counter() - started,
              "loss_first_tenth_mean": float(np.mean(losses[:tenth])), "loss_last_tenth_mean": float(np.mean(losses[-tenth:])),
              "loss_curve": [round(float(np.mean(losses[i:i + 50])), 5) for i in range(0, steps, 50)]}
    return model, stats, record


def summary(scene: dict, stats: toy_task.ActionStats, chunk: torch.Tensor) -> dict:
    """Success and shape of sampled chunks (normalized units in, table units judged)."""
    verdict = toy_task.judge(scene, stats.unnormalize(chunk.numpy().astype(np.float64)))
    return {"success": float(np.mean(verdict["error"] < toy_task.SUCCESS_RADIUS)),
            "reaches_other_block": float(np.mean(verdict["error_other"] < toy_task.SUCCESS_RADIUS)),
            "end_error_median": float(np.median(verdict["error"])),
            "bend_abs_mean": float(np.mean(np.abs(verdict["bend"]))),
            "bends_left_share": float(np.mean(verdict["bend"] > 0))}


def rms(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((a - b) ** 2)))


@torch.no_grad()
def experiments(model: TinyPi, stats: toy_task.ActionStats, seed: int, scenes_count: int = 1000) -> dict:
    rng = np.random.default_rng(seed + 10)
    scene = toy_task.scenes(scenes_count, rng)
    obs = tensors(toy_task.model_inputs(scene))
    config = model.config
    shape = (scenes_count, config.horizon, config.action_dim)
    noise = torch.as_tensor(rng.standard_normal(shape), dtype=torch.float32)
    out = {"scenes": scenes_count}

    # the number of integration steps
    chunks = {k: model.sample_actions(obs, noise, k) for k in STEP_COUNTS}
    out["steps"] = {str(k): {**summary(scene, stats, chunks[k]), "to_10_steps_rms": rms(chunks[k], chunks[10]),
                             "to_50_steps_rms": rms(chunks[k], chunks[50])} for k in STEP_COUNTS}

    # one input changed, the noise is the same
    reference = chunks[10]
    cases = {
        "reference": {},
        "wrong prompt": {"color": 1 - scene["color"]},
        "empty prompt": {"empty_prompt": True},
        "image black": {"black_image": True},
        "random state": {"state": rng.uniform(0.12, 0.88, size=scene["hand"].shape)},
    }
    out["variants"] = {}
    for name, change in cases.items():
        chunk = model.sample_actions(tensors(toy_task.model_inputs(scene, **change)), noise, 10)
        out["variants"][name] = {**summary(scene, stats, chunk), "to_reference_rms": rms(chunk, reference)}

    # the noise decides the side of the bend
    seeds = 8
    many = [model.sample_actions(obs, torch.as_tensor(rng.standard_normal(shape), dtype=torch.float32), 10)
            for _ in range(seeds)]
    bends = np.stack([toy_task.judge(scene, stats.unnormalize(c.numpy().astype(np.float64)))["bend"] for c in many])
    left = (bends > 0).sum(axis=0)
    pairs = [rms(many[i], many[j]) for i in range(seeds) for j in range(i + 1, seeds)]
    mean_chunk = torch.stack(many).mean(dim=0)
    out["noise_seed"] = {"seeds": seeds, "pairwise_rms": float(np.mean(pairs)),
                         "scenes_with_both_sides": float(np.mean((left > 0) & (left < seeds))),
                         "bends_left_share": float(np.mean(bends > 0)),
                         "mean_chunk": summary(scene, stats, mean_chunk)}

    # the cache gives the same numbers
    with_cache = model.sample_actions(obs, noise, 10, use_cache=True)
    without = model.sample_actions(obs, noise, 10, use_cache=False)
    one = {k: v[:1] for k, v in obs.items()}
    x, t = noise[:1], torch.full((1,), 0.5)

    def clock(fn, repeats=200):
        fn()
        times = []
        for _ in range(repeats):
            tick = time.perf_counter()
            fn()
            times.append((time.perf_counter() - tick) * 1e3)
        return float(np.median(times))

    prefix_mask, cache = model.prefix_pass(one)
    pairs_full, pairs_cache = fm_cache.attention_pairs(config.prefix_tokens, config.suffix_tokens, 10)
    out["cache"] = {
        "max_abs_difference": float(torch.max(torch.abs(with_cache - without))),
        "prefix_pass_ms": clock(lambda: model.prefix_pass(one)),
        "suffix_step_ms": clock(lambda: model.suffix_step(one, prefix_mask, cache, x, t)),
        "joint_pass_ms": clock(lambda: model.joint_velocity(one, x, t)),
        "attention_pairs_10_steps_without_cache": pairs_full, "attention_pairs_10_steps_with_cache": pairs_cache,
    }

    # the loss at fixed times
    actions = torch.as_tensor(stats.normalize(scene["actions"]), dtype=torch.float32)
    out["loss_by_time"] = {str(t_fixed): float(model.compute_loss(obs, actions, noise,
                                                                 torch.full((scenes_count,), t_fixed)).mean())
                           for t_fixed in TIMES}

    # one call in its steps, and some paths for the figure
    count = 6
    few = {k: v[:count] for k, v in obs.items()}
    final, path = model.sample_actions(few, noise[:count], 10, return_path=True)
    prefix_mask, cache = model.prefix_pass(few)
    trace = []
    for i in range(10):
        t_i = 1.0 - i / 10
        v = model.suffix_step(few, prefix_mask, cache, path[i], torch.full((count,), t_i))
        trace.append({"step": i, "time": t_i, "velocity_rms": float(torch.sqrt(torch.mean(v**2))),
                      "distance_to_final_rms": rms(path[i], final),
                      "one_jump_error_rms": rms(path[i] - t_i * v, final)})
    out["one_call"] = trace
    figure_scene = {k: v[:count] for k, v in scene.items()}
    figure = {"hand": figure_scene["hand"].round(4).tolist(), "goal": figure_scene["goal"].round(4).tolist(),
              "other": figure_scene["other"].round(4).tolist(), "color": figure_scene["color"].tolist(),
              "prompt": [" ".join(toy_task.prompt_for(toy_task.COLORS[c], t))
                         for c, t in zip(figure_scene["color"], figure_scene["template"])], "paths": {}}
    for k in (1, 10):
        seeds_paths = []
        for s in range(6):
            extra = torch.as_tensor(np.random.default_rng(seed + 100 + s).standard_normal((count, *shape[1:])),
                                    dtype=torch.float32)
            chunk = stats.unnormalize(model.sample_actions(few, extra, k).numpy().astype(np.float64))
            seeds_paths.append((figure_scene["hand"][:, None] + np.cumsum(chunk, axis=1)).round(4).tolist())
        figure["paths"][str(k)] = seeds_paths
    out["figure"] = figure
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=pathlib.Path, default=RESULTS / "tiny_pi.json")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads. The stored results use 1")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)

    model, stats, record = train(args.steps, args.batch, args.seed)
    config = model.config
    results = {
        "meta": {"torch": torch.__version__, "threads": args.threads, "seed": args.seed,
                 "prefix_tokens": config.prefix_tokens, "image_tokens": config.image_tokens,
                 "prompt_slots": config.max_prompt, "suffix_tokens": config.suffix_tokens,
                 "width_vlm": config.width_vlm, "width_action": config.width_action, "depth": config.depth,
                 "parameters": count_parameters(model),
                 "action_mean": stats.mean.round(6).tolist(), "action_std": stats.std.round(6).tolist()},
        "training": record,
        **experiments(model, stats, args.seed),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    steps = results["steps"]
    print(f"[train_tiny] {record['seconds']:.0f} s, loss {record['loss_first_tenth_mean']:.3f} -> "
          f"{record['loss_last_tenth_mean']:.3f}; success with 10 steps {steps['10']['success']:.3f}, "
          f"with 1 step {steps['1']['success']:.3f}; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
