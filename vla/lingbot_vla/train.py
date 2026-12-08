"""Train TinyLingBot on the toy task, change one design choice at a time, and measure the effect.

Variants (one process each, one CPU thread each):

    base          AdaRMSNorm in the action expert, L1 flow loss, the upstream time sampler, 400 demonstrations
    l2            squared flow loss (the paper, eq. 4) in place of L1 (the released configs)
    no_ada        plain RMSNorm in the action expert: the time enters only through the action-time MLP
    exact_beta    the exact Beta(1.5, 1) time sampler in place of the upstream one
    depth         4 depth queries for each view and the depth alignment loss (weight 0.1)
    few           60 demonstrations
    few_depth     60 demonstrations with the depth queries and loss

Evaluation on 200 new scenes: open-loop error, closed-loop success for chunk lengths 1 to 12, denoising steps,
an empty prompt, a prompt that changes during the episode, a bell that moves, cameras that are off.
Writes results/tiny_training.json, results/beta_sampler.json and the weights of the base model as
results/tiny_lingbot_base.npz (float32, for tiny_numpy.py and explore.py).

    python -m vla.lingbot_vla.train --workers 14
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")       # before NumPy: each worker uses one thread
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse        # noqa: E402
import dataclasses     # noqa: E402
import json            # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib         # noqa: E402
import platform        # noqa: E402
import time            # noqa: E402

import numpy as np     # noqa: E402

from vla.lingbot_vla import mechanisms as mech  # noqa: E402
from vla.lingbot_vla import toy_task as T       # noqa: E402

RESULTS = pathlib.Path(__file__).resolve().parent / "results"
VARIANTS = {
    "base": {},
    "l2": {"kind": "fm"},
    "no_ada": {"ada_norm": False},
    "exact_beta": {"exact_beta": True},
    "depth": {"depth_queries": 4, "depth_weight": 0.1},
    "few": {"scenes": 60},
    "few_depth": {"scenes": 60, "depth_queries": 4, "depth_weight": 0.1},
}


@dataclasses.dataclass
class RunConfig:
    name: str = "base"
    seed: int = 0
    scenes: int = 400          # demonstrations; 0 draws new scenes for each batch
    steps: int = 16000
    batch: int = 64
    lr: float = 1e-3
    kind: str = "L1_fm"
    ada_norm: bool = True
    exact_beta: bool = False
    depth_queries: int = 0
    depth_weight: float = 0.0
    eval_scenes: int = 200
    out: str = str(RESULTS)    # folder of tiny_lingbot_base.npz (written by base, seed 0)


def policy_for(model, stats, steps: int = 10, seed: int = 0, img_masks=None, empty_prompt: bool = False):
    """A closed-loop policy: robot units in, a chunk in robot units out."""
    import torch
    from vla.lingbot_vla.tiny_lingbot import to_torch

    gen = torch.Generator().manual_seed(seed)

    def act(batch: dict) -> np.ndarray:
        batch = T.normalized(batch, stats)
        if img_masks is not None:
            batch["img_masks"] = np.broadcast_to(np.asarray(img_masks, bool), batch["img_masks"].shape).copy()
        if empty_prompt:
            batch["lang_masks"] = np.zeros_like(batch["lang_masks"])
        b = to_torch(batch)
        noise = torch.randn(b["state"].shape[0], T.HORIZON, T.MAX_DIM, generator=gen)
        return stats.unnorm(model.sample(b, noise, steps))
    return act


def rollout_switch(policy, scenes: T.Scenes, execute: int, switch_step: int) -> dict:
    """The prompt names the other bell from `switch_step` on. Success is judged for the new bell."""
    n = len(scenes)
    hands = scenes.hands.copy()
    grip = np.ones((n, 2))
    plan, used = None, execute
    color = scenes.color.copy()
    for step in range(T.EPISODE):
        if step == switch_step:
            color = 1 - color
        if used >= execute or plan is None:
            demo = {"hands": hands[:, None].repeat(T.EPISODE + 1, 1), "grip": grip[:, None].repeat(T.EPISODE + 1, 1)}
            batch = T.batch_at(scenes, demo, np.zeros(n, dtype=int), color=color)
            plan, used = policy(batch), 0
        hands, grip = T.from_vector(plan[:, used])
        used += 1
    idx = np.arange(n)
    goal = np.concatenate([scenes.bells[idx, color], scenes.heights[idx, color, None]], axis=1)
    error = np.linalg.norm(hands[idx, scenes.arm] - goal, axis=1)
    success = (error < T.SUCCESS_RADIUS) & (grip[idx, scenes.arm] < 0.5)
    return {"success_rate": float(success.mean()), "end_error_mean": float(error.mean())}


def evaluate(model, stats, cfg: RunConfig) -> dict:
    import torch
    from vla.lingbot_vla.tiny_lingbot import to_torch

    rng = np.random.default_rng(10_000 + cfg.seed)
    scenes = T.make_scenes(cfg.eval_scenes, rng)
    demo = T.episodes(scenes)
    frames = rng.integers(0, T.EPISODE, len(scenes))
    batch = T.batch_at(scenes, demo, frames)
    b = to_torch(T.normalized(batch, stats))
    noise = torch.randn(len(scenes), T.HORIZON, T.MAX_DIM, generator=torch.Generator().manual_seed(1))
    out = {"open_loop": {}, "closed_loop": {}}
    for steps in (1, 2, 3, 5, 10, 20):
        pred = stats.unnorm(model.sample(b, noise, steps))
        out["open_loop"][f"steps_{steps}"] = T.open_loop(pred, batch["actions"], batch["joint_mask"][0:1])["mae"]
    z_true = batch["actions"][np.arange(len(scenes)), -1, np.where(scenes.arm == 0, 2, 5)]
    pred = stats.unnorm(model.sample(b, noise, 10))
    z_pred = pred[np.arange(len(scenes)), -1, np.where(scenes.arm == 0, 2, 5)]
    out["open_loop"]["z_last_step_mae"] = float(np.abs(z_pred - z_true).mean())
    cl = out["closed_loop"]
    for execute in (1, 2, 4, 8, 12):
        cl[f"execute_{execute}"] = T.rollout(policy_for(model, stats), scenes, execute)
    for steps in (1, 2, 5, 10):
        cl[f"steps_{steps}_execute_4"] = T.rollout(policy_for(model, stats, steps=steps), scenes, 4)
    for execute in (2, 4, 12):
        cl[f"push_at_8_execute_{execute}"] = T.rollout(policy_for(model, stats), scenes, execute, push_step=8,
                                                       push=(0.12, 0.0))
        cl[f"switch_at_6_execute_{execute}"] = rollout_switch(policy_for(model, stats), scenes, execute, 6)
    cl["empty_prompt_execute_4"] = T.rollout(policy_for(model, stats, empty_prompt=True), scenes, 4)
    for name, keep in {"top_only": (1, 0, 0), "wrists_only": (0, 1, 1), "no_cameras": (0, 0, 0)}.items():
        cl[f"cameras_{name}_execute_4"] = T.rollout(policy_for(model, stats, img_masks=keep), scenes, 4)
    return out


def time_sampling(model, stats) -> dict:
    """Wall time of 10 steps with the prefix cache and without it (batch 1 and 64, one thread)."""
    import torch
    from vla.lingbot_vla.tiny_lingbot import to_torch

    rng = np.random.default_rng(5)
    out = {}
    for n in (1, 64):
        scenes = T.make_scenes(n, rng)
        b = to_torch(T.normalized(T.batch_at(scenes, T.episodes(scenes), np.zeros(n, dtype=int)), stats))
        noise = torch.randn(n, T.HORIZON, T.MAX_DIM)
        for cache in (True, False):
            model.sample(b, noise, 10, use_cache=cache)
            t0 = time.perf_counter()
            for _ in range(5):
                model.sample(b, noise, 10, use_cache=cache)
            out[f"batch_{n}_{'cache' if cache else 'no_cache'}_s"] = (time.perf_counter() - t0) / 5
    return out


def train_one(cfg: RunConfig) -> dict:
    import torch
    torch.set_num_threads(1)
    from vla.lingbot_vla.tiny_lingbot import TinyConfig, TinyLingBot, count_parameters, export_weights, to_torch

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    stats = T.fit_stats(np.random.default_rng(123))
    scenes = T.make_scenes(cfg.scenes, rng) if cfg.scenes else None
    demo = T.episodes(scenes) if cfg.scenes else None
    model = TinyLingBot(TinyConfig(ada_norm=cfg.ada_norm, depth_queries=cfg.depth_queries))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    curve, t0 = [], time.perf_counter()
    window = {"flow": [], "depth": []}
    for step in range(1, cfg.steps + 1):
        if cfg.scenes:                                                      # a fixed set of demonstrations
            pick = rng.integers(0, cfg.scenes, cfg.batch)
            sub, sub_demo = scenes.subset(pick), {k: v[pick] for k, v in demo.items()}
        else:                                                               # new scenes in each batch
            sub = T.make_scenes(cfg.batch, rng)
            sub_demo = T.episodes(sub)
        sub.template = rng.integers(0, len(T.TEMPLATES), cfg.batch)      # the same task in other words
        b = to_torch(T.normalized(T.batch_at(sub, sub_demo,
                                            rng.integers(0, T.EPISODE, cfg.batch), noise=T.STATE_NOISE, rng=rng),
                                  stats))
        time_t = torch.as_tensor(mech.training_time(cfg.batch, rng, cfg.exact_beta), dtype=torch.float32)
        noise = torch.randn(cfg.batch, T.HORIZON, T.MAX_DIM)
        lr = cfg.lr * min(1.0, step / 100)                                  # 100 warmup steps, then constant
        for group in opt.param_groups:
            group["lr"] = lr
        losses = model.loss(b, noise, time_t, cfg.kind, cfg.depth_weight)
        opt.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        window["flow"].append(float(losses["flow"].detach()))
        if "depth" in losses:
            window["depth"].append(float(losses["depth"].detach()))
        if step % 100 == 0:
            curve.append({"step": step, "flow": float(np.mean(window["flow"])),
                          "depth": float(np.mean(window["depth"])) if window["depth"] else None})
            window = {"flow": [], "depth": []}
    train_s = time.perf_counter() - t0
    model.eval()
    config = {k: v for k, v in dataclasses.asdict(cfg).items() if k != "out"}   # no local paths in results
    result = {"config": config, "parameters": count_parameters(model), "train_seconds": train_s,
              "curve": curve, "eval": evaluate(model, stats, cfg)}
    if cfg.name == "base" and cfg.seed == 0:
        result["sampling_time"] = time_sampling(model, stats)
        weights = export_weights(model)
        weights["stats.q01"] = stats.q01.astype(np.float32)
        weights["stats.q99"] = stats.q99.astype(np.float32)
        np.savez_compressed(pathlib.Path(cfg.out) / "tiny_lingbot_base.npz", **weights)
        result["weights_file"] = "tiny_lingbot_base.npz"
    return result


def beta_sampler_study(n: int = 2_000_000, seed: int = 0) -> dict:
    """The upstream time sampler against the exact Beta(1.5, 1): moments, tails, Kolmogorov-Smirnov distance."""
    from scipy import stats as st

    rng = np.random.default_rng(seed)
    up = mech.sample_beta_upstream(1.5, 1.0, n, rng)
    ex = mech.sample_beta_joehnk(1.5, 1.0, n, rng)
    ref = st.beta(1.5, 1.0)
    out = {"n": n, "seed": seed, "exact": {"mean": float(ref.mean()), "var": float(ref.var())}}
    for name, x in (("upstream", up), ("joehnk_with_rejection", ex)):
        out[name] = {"mean": float(x.mean()), "var": float(x.var()), "ks_to_beta": float(st.kstest(x, ref.cdf).statistic),
                     "p_above_0.9": float((x > 0.9).mean()), "p_below_0.1": float((x < 0.1).mean())}
    out["exact"]["p_above_0.9"] = float(ref.sf(0.9))
    out["exact"]["p_below_0.1"] = float(ref.cdf(0.1))
    # acceptance rate of the rejection step: P(U^(1/a) + V^(1/b) <= 1)
    u, v = rng.random(n) ** (1 / 1.5), rng.random(n) ** (1 / 1.0)
    out["joehnk_acceptance"] = float((u + v <= 1).mean())
    # histogram on 20 bins for the notebook and the figure
    edges = np.linspace(0, 1, 21)
    out["histogram"] = {"edges": edges.tolist(), "upstream": np.histogram(up, edges, density=True)[0].tolist(),
                        "exact": [float((ref.cdf(b) - ref.cdf(a)) * 20) for a, b in zip(edges[:-1], edges[1:])]}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--first-seed", type=int, default=0, help="seeds first-seed .. first-seed + seeds - 1")
    parser.add_argument("--append", action="store_true",
                        help="keep the runs of an existing tiny_training.json (other seeds) and add the new ones")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--out", default=str(RESULTS))
    args = parser.parse_args()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = [RunConfig(name=v, seed=s, steps=args.steps, out=str(out_dir), **VARIANTS[v])
               for v in args.variants.split(",") for s in range(args.first_seed, args.first_seed + args.seeds)]
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(min(args.workers, len(configs))) as pool:
        runs = pool.map(train_one, configs, chunksize=1)
        beta = pool.apply(beta_sampler_study)
    (out_dir / "beta_sampler.json").write_text(json.dumps(beta, indent=1) + "\n")
    import torch
    call = {"job": os.environ.get("SLURM_JOB_ID", "manual"), "node": os.environ.get("IMV_NODE_ALIAS", "unknown"),
            "seeds": sorted({c.seed for c in configs}), "workers": args.workers,
            "wall_seconds": time.perf_counter() - t0}
    path = out_dir / "tiny_training.json"
    old = json.loads(path.read_text()) if args.append and path.exists() else {"runs": [], "calls": []}
    new_keys = {(r["config"]["name"], r["config"]["seed"]) for r in runs}
    kept = [r for r in old["runs"] if (r["config"]["name"], r["config"]["seed"]) not in new_keys]
    summary = {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
               "calls": old.get("calls", []) + [call], "variants": VARIANTS,
               "runs": sorted(kept + runs, key=lambda r: (list(VARIANTS).index(r["config"]["name"]), r["config"]["seed"]))}
    path.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[train] {len(runs)} runs in {call['wall_seconds']:.0f} s -> {path} ({len(summary['runs'])} runs in the file)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
