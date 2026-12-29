"""The experiments of the lesson. Each one writes a results file with every number, and a figure from that file.

    python -m integrations.xsoma.experiments all --workers 32     # all three experiments and the figures
    python -m integrations.xsoma.experiments learning|gradient|world_model|figures

learning     trains the small imagination learner for each variant and seed, then scores each checkpoint
             with one evaluator. Writes results/toy_learning.json.
gradient     compares three gradient estimates of the same return. Writes results/toy_gradient.json.
world_model  trains the world model on one step and on windows of 8 steps. Writes results/toy_world_model.json.

The rules of the upstream repository apply here in small (README, "How this repository proves its claims"):
seeds for each variant, one evaluator, a pass rule that must hold for 3 checkpoints, results files, one figure script.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import multiprocessing
import os
import platform
import time
from pathlib import Path

# One thread for each process: the networks are small, and the runs go in parallel.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2, 3, 4)
ITERATIONS, CKPT_ITERS, EVAL_N = 800, 25, 512
# The pass rule of the small task: the tracking score of 512 evaluation episodes (maximum 2.0) and no falls,
# for 3 checkpoints in a row. tests/test_xsoma.py checks that the hand controller of toy_task.py passes the two limits.
TARGET = {"tracking": 1.75, "success": 0.99}
HELD = 3
# Each variant changes the default configuration of imagination.Config in the listed fields only.
VARIANTS = {
    "default": {},
    "horizon_16": {"horizon": 16},
    "horizon_8": {"horizon": 8},
    "fall_none": {"fall_gradient": "none"},
    "fall_soft": {"fall_gradient": "soft"},
    "no_penalty_st": {"upright_weight": 0.0},
    "no_penalty_none": {"upright_weight": 0.0, "fall_gradient": "none"},
    "no_penalty_soft": {"upright_weight": 0.0, "fall_gradient": "soft"},
    "one_step_model": {"wm_window": 1},
    "updates_3_fresh": {"pi_updates": 3},
    "updates_3_stale": {"pi_updates": 3, "stale_learners": 3},
}
LABELS = {
    "default": "default: 48 steps, fall gradient straight-through",
    "horizon_16": "horizon 16 steps", "horizon_8": "horizon 8 steps",
    "fall_none": "fall gradient: none", "fall_soft": "fall flag: sigmoid value",
    "no_penalty_st": "no angle penalty, straight-through", "no_penalty_none": "no angle penalty, no fall gradient",
    "no_penalty_soft": "no angle penalty, sigmoid value",
    "one_step_model": "world model fit on 1 step",
    "updates_3_fresh": "3 updates, each from the new policy", "updates_3_stale": "3 updates from one old policy",
}
COLORS = {"state": "#3078db", "uncertainty": "#bd601c", "data": "#168874", "weight": "#c05192", "model": "#7d6cc4"}


def first_held(flags, held=HELD):
    run = 0
    for i, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run == held:
            return i - held + 1
    return None


def meets(row, target=TARGET):
    return all(row[k] >= v for k, v in target.items())


def machine():
    """What ran the experiment. No host name: only the kind of machine."""
    return {"python": platform.python_version(), "machine": platform.machine(), "cpus": len(os.sched_getaffinity(0)),
            "slurm_job": os.environ.get("SLURM_JOB_ID")}


# ------------------------------------------------------------------ experiment 1: learning curves
def run_one(job):
    """One training run and the evaluation of its checkpoints. Runs in its own process."""
    variant, seed, iterations = job
    from . import imagination as im

    cfg = im.Config(iterations=iterations, ckpt_iters=CKPT_ITERS, **VARIANTS[variant])
    t0 = time.perf_counter()
    checkpoints, learner, _ = im.train(cfg, seed)
    rows = im.evaluate_checkpoints(checkpoints, learner, n=EVAL_N, seed=1)
    keep = ("it", "env_steps", "train_s", "tracking", "success", "err_v", "len", "wm_loss")
    return {"variant": variant, "seed": seed, "wall_s": time.perf_counter() - t0,
            "rows": [{k: (round(r[k], 5) if isinstance(r[k], float) else r[k]) for k in keep} for r in rows]}


def summarize_variant(runs):
    hits = [first_held([meets(r) for r in run["rows"]]) for run in runs]
    steps = [run["rows"][i]["env_steps"] for run, i in zip(runs, hits) if i is not None]
    out = {"runs": len(runs), "passed": len(steps), "steps_to_target": steps,
           "end_tracking": [run["rows"][-1]["tracking"] for run in runs],
           "end_success": [run["rows"][-1]["success"] for run in runs],
           "end_err_v": [run["rows"][-1]["err_v"] for run in runs]}
    if steps:
        out |= {"mean_steps": float(np.mean(steps)), "min_steps": int(np.min(steps)), "max_steps": int(np.max(steps))}
    return out


def learning(out_dir, workers, seeds=SEEDS, iterations=ITERATIONS, variants=tuple(VARIANTS)):
    from . import toy_task as task

    jobs = [(v, s, iterations) for v in variants for s in seeds]
    ctx = multiprocessing.get_context("spawn")  # JAX does not survive a fork
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        done = list(pool.map(run_one, jobs))
    hand = task.evaluate(task.hand_controller, n=EVAL_N, seed=1)
    zero = task.evaluate(lambda obs: np.zeros(obs.shape[0]), n=EVAL_N, seed=1)
    res = {"target": TARGET, "held": HELD, "iterations": iterations, "ckpt_iters": CKPT_ITERS, "eval_n": EVAL_N,
           "seeds": list(seeds), "machine": machine(), "hand_controller": hand, "zero_action": zero,
           "variants": {v: {"changes": VARIANTS[v], "summary": summarize_variant([d for d in done if d["variant"] == v]),
                            "runs": [d for d in done if d["variant"] == v]} for v in variants}}
    (out_dir / "toy_learning.json").write_text(json.dumps(res, indent=1) + "\n")
    for v in variants:
        s = res["variants"][v]["summary"]
        print(f"{v:18s} passed {s['passed']}/{s['runs']}  steps to target {s.get('mean_steps', float('nan')):9.0f}"
              f"  end tracking {np.mean(s['end_tracking']):.3f}  end success {np.mean(s['end_success']):.3f}")
    return res


# ------------------------------------------------------------------ experiment 2: three gradient estimates
def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def pairwise_cosine(vectors):
    """Mean cosine between each pair of the given vectors. 1 means that each estimate points the same way."""
    v = np.asarray(vectors)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-30)
    c = v @ v.T
    return float(c[np.triu_indices(len(v), 1)].mean())


def gradient(out_dir, stages=(150, 400), sizes=(16, 64, 256, 1024, 4096), batches=12, sigma=0.3, seed=0):
    """How many rollouts does a gradient estimate need? Three estimates of the gradient of one return.

    pathwise_model    through the learned world model (the training gradient of the lesson, with action noise)
    pathwise_physics  through the true physics (the reference: a perfect world model)
    score_function    from the true physics without its derivative (what a model-free method can use)
    Each estimate is made `batches` times from new start states and new noise. The score is the mean cosine between
    two such estimates. Then the three means over all rollouts of the largest size are compared with each other.
    """
    import jax
    from jax.flatten_util import ravel_pytree

    from . import imagination as im

    res = {"sizes": list(sizes), "batches": batches, "sigma": sigma, "machine": machine(), "stages": {}}
    for stage in stages:
        cfg = im.Config(iterations=stage, ckpt_iters=stage)
        _, learner, buffer = im.train(cfg, seed)
        pi, model = learner.pi, im.model_dynamics(learner.wm, learner.norm)
        estimators = {
            "pathwise_model": jax.jit(lambda p, s, n, e: ravel_pytree(im.pathwise_gradient(p, model, s, n, e, cfg, sigma))[0]),
            "pathwise_physics": jax.jit(lambda p, s, n, e: ravel_pytree(im.pathwise_gradient(p, im.physics_dynamics, s, n, e, cfg, sigma))[0]),
            "score_function": jax.jit(lambda p, s, n, e: ravel_pytree(im.score_function_gradient(p, im.physics_dynamics, s, n, e, cfg, sigma))[0]),
        }
        rng = np.random.default_rng(seed + 100)
        out = {name: {"pairwise_cosine": [], "norm": []} for name in estimators}
        last = {}
        for size in sizes:
            grads = {name: [] for name in estimators}
            for _ in range(batches):
                start = buffer.sample_starts(rng, size, cfg.cmd_fresh)
                noise = rng.uniform(-1.0, 1.0, (cfg.horizon, 2, size)).astype(np.float32)
                eps = rng.standard_normal((cfg.horizon, size)).astype(np.float32)
                for name, fn in estimators.items():
                    grads[name].append(np.asarray(fn(pi, start, noise, eps), np.float64))
            for name in estimators:
                out[name]["pairwise_cosine"].append(pairwise_cosine(grads[name]))
                out[name]["norm"].append(float(np.mean([np.linalg.norm(g) for g in grads[name]])))
            last = {name: np.mean(grads[name], 0) for name in estimators}
        res["stages"][str(stage)] = {
            "estimates": out,
            "rollouts_in_mean": sizes[-1] * batches,
            "cosine_model_to_physics": cosine(last["pathwise_model"], last["pathwise_physics"]),
            "cosine_score_to_physics": cosine(last["score_function"], last["pathwise_physics"]),
            "norm_ratio_model_to_physics": float(np.linalg.norm(last["pathwise_model"]) / np.linalg.norm(last["pathwise_physics"])),
        }
        s = res["stages"][str(stage)]
        print(f"iteration {stage}: model to physics {s['cosine_model_to_physics']:.3f}, score to physics {s['cosine_score_to_physics']:.3f}")
        for name in estimators:
            print(f"  {name:17s}", " ".join(f"{c:6.3f}" for c in out[name]["pairwise_cosine"]))
    (out_dir / "toy_gradient.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


# ------------------------------------------------------------------ experiment 3: one-step or open-loop world model
def record(seed, steps, n=256):
    """`steps` steps of n carts. Each cart uses the hand controller times its own factor in 0..1.5, plus noise."""
    from . import imagination as im
    from . import toy_task as task

    sim, rng = task.ToySim(n, seed), np.random.default_rng(seed)
    factor = rng.uniform(0.0, 1.5, n)
    buffer = im.Buffer(steps, n)
    for _ in range(steps):
        buffer.add(sim.step(factor * task.hand_controller(sim.observe()) + 0.3 * rng.standard_normal(n)))
    return buffer


def world_model(out_dir, seeds=SEEDS, windows=(1, 8), updates=3000, horizons=(1, 8, 24, 48)):
    """Fit the world model on windows of 1 step or of 8 steps, then roll it out 48 steps on new data."""
    import jax.numpy as jnp

    from . import imagination as im

    res = {"windows": list(windows), "updates": updates, "horizons": list(horizons), "seeds": list(seeds),
           "machine": machine(), "runs": []}
    for seed in seeds:
        train, test = record(seed, 300), record(seed + 500, max(horizons))
        d = test.data
        keep = d["cut"][:-1].sum(0) == 0  # carts whose 48 steps have no reset and no push
        truth = d["s1"][:, keep]  # (48, carts, 3)
        for window in windows:
            cfg = im.Config(wm_window=window, wm_batches=1)
            learner, rng = im.Learner(cfg, seed), np.random.default_rng(seed)
            for row in range(train.steps):
                learner.norm = learner._ingest(learner.norm, train.data["s"][row].T, train.data["a"][row],
                                               train.data["s1"][row].T, train.data["xi"][row])
            for _ in range(updates):
                learner.update_world_model(train, rng)
            pred = im.wm_rollout(learner.wm, learner.norm, tuple(jnp.asarray(d["s"][0, keep].T)), jnp.asarray(d["a"][:, keep].T),
                                 jnp.asarray(d["xi"][0, keep]))
            pred = np.stack([np.asarray(x) for x in pred], -1)  # (carts, 48, 3)
            err = pred - np.moveaxis(truth, 0, 1)
            rmse = np.sqrt((err**2).mean(0))  # (48, 3): speed, angle, angular speed
            res["runs"].append({"seed": seed, "window": window, "test_carts": int(keep.sum()),
                                "rmse_v": [float(rmse[h - 1, 0]) for h in horizons],
                                "rmse_theta": [float(rmse[h - 1, 1]) for h in horizons],
                                "rmse_theta_curve": [round(float(x), 6) for x in rmse[:, 1]]})
    for window in windows:
        rows = [r for r in res["runs"] if r["window"] == window]
        mean = np.mean([r["rmse_theta"] for r in rows], 0)
        res[f"mean_rmse_theta_window_{window}"] = [float(x) for x in mean]
        print(f"window {window}: angle error (rad) after {horizons} steps:", " ".join(f"{x:.4f}" for x in mean))
    (out_dir / "toy_world_model.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


# ------------------------------------------------------------------ figures, from the results files only
def figures(res_dir, fig_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(exist_ok=True)
    made = []
    if (res_dir / "toy_learning.json").exists():
        res = json.loads((res_dir / "toy_learning.json").read_text())
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.25]})
        ax = axes[0]
        for run in res["variants"]["default"]["runs"]:
            x = [r["env_steps"] / 1e3 for r in run["rows"]]
            ax.plot(x, [r["tracking"] for r in run["rows"]], color=COLORS["state"], lw=1.3, alpha=0.8)
        ax.axhline(res["target"]["tracking"], color="#555555", ls="--", lw=1, label=f"target {res['target']['tracking']}")
        ax.axhline(res["hand_controller"]["tracking"], color=COLORS["uncertainty"], ls=":", lw=1.3,
                   label=f"hand controller {res['hand_controller']['tracking']:.2f}")
        ax.set(xlabel="environment steps (thousands)", ylabel="tracking score of 512 episodes (max 2.0)",
               title=f"Default variant, {len(res['seeds'])} seeds, same evaluator for each checkpoint")
        ax.legend(fontsize=8, loc="lower right")
        ax = axes[1]
        names = list(res["variants"])
        for y, name in enumerate(names):
            s = res["variants"][name]["summary"]
            ax.plot([v / 1e3 for v in s["steps_to_target"]], [y] * s["passed"], "o", color=COLORS["state"], ms=6, mec="white")
            if s["passed"]:
                ax.plot([s["mean_steps"] / 1e3], [y], "|", color="#111111", ms=16, mew=2)
            ax.text(1.01, y, f"{s['passed']} of {s['runs']} pass", transform=ax.get_yaxis_transform(), va="center", fontsize=8,
                    color=COLORS["uncertainty"] if s["passed"] < s["runs"] else "#333333")
        ax.set_yticks(range(len(names)), [LABELS[n] for n in names], fontsize=8.5)
        ax.invert_yaxis()
        ax.set(xlabel="environment steps to target (thousands). Dot: one seed. Bar: mean.",
               title=f"Pass rule: tracking >= {res['target']['tracking']} and at most 1 % falls, for {res['held']} checkpoints in a row")
        for a in axes:
            a.grid(alpha=0.25)
            a.title.set_fontsize(9.5)
        fig.savefig(fig_dir / "toy_learning.png", dpi=150)
        plt.close(fig)
        made.append("toy_learning.png")
    if (res_dir / "toy_gradient.json").exists():
        res = json.loads((res_dir / "toy_gradient.json").read_text())
        style = {"pathwise_model": (COLORS["model"], "through the learned world model"),
                 "pathwise_physics": (COLORS["state"], "through the true physics"),
                 "score_function": (COLORS["uncertainty"], "score function, no derivative of the physics")}
        fig, axes = plt.subplots(1, len(res["stages"]), figsize=(5.6 * len(res["stages"]), 3.9), constrained_layout=True, squeeze=False)
        for ax, (stage, s) in zip(axes[0], res["stages"].items()):
            for name, (color, label) in style.items():
                ax.plot(res["sizes"], s["estimates"][name]["pairwise_cosine"], "o-", color=color, label=label, lw=1.6, ms=4)
            ax.set_xscale("log", base=2)
            ax.set(xlabel="rollouts of one estimate", ylabel="mean cosine between two estimates",
                   title=f"Policy after {stage} iterations: do two estimates agree?", ylim=(-0.05, 1.03))
            ax.grid(alpha=0.25)
            ax.title.set_fontsize(9.5)
        axes[0][0].legend(fontsize=8, loc="center right")
        fig.savefig(fig_dir / "toy_gradient.png", dpi=150)
        plt.close(fig)
        made.append("toy_gradient.png")
    if (res_dir / "toy_world_model.json").exists():
        res = json.loads((res_dir / "toy_world_model.json").read_text())
        fig, ax = plt.subplots(figsize=(6.2, 3.9), constrained_layout=True)
        color = {1: COLORS["uncertainty"], 8: COLORS["model"]}
        for i, run in enumerate(res["runs"]):
            first = i < len(res["windows"])
            ax.plot(range(1, len(run["rmse_theta_curve"]) + 1), run["rmse_theta_curve"], color=color.get(run["window"], "#555555"),
                    lw=1.2, alpha=0.85, label=f"fit on windows of {run['window']} step{'s' if run['window'] > 1 else ''}" if first else None)
        ax.set_yscale("log")
        ax.set(xlabel="open-loop steps (1 step = 0.02 s)", ylabel="error of the pole angle (rad, RMS)",
               title=f"World model on new data: {len(res['seeds'])} seeds for each window length")
        ax.grid(alpha=0.25, which="both")
        ax.title.set_fontsize(9.5)
        ax.legend(fontsize=8)
        fig.savefig(fig_dir / "toy_world_model.png", dpi=150)
        plt.close(fig)
        made.append("toy_world_model.png")
    print("figures:", ", ".join(made))
    return made


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=("all", "learning", "gradient", "world_model", "figures"))
    p.add_argument("--workers", type=int, default=max(1, len(os.sched_getaffinity(0)) // 2))
    p.add_argument("--out", default=str(HERE / "results"))
    p.add_argument("--figures", default=str(HERE / "figures"))
    p.add_argument("--quick", action="store_true", help="a smoke run: 2 seeds, 2 variants, few iterations")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if a.what in ("all", "learning"):
        if a.quick:
            learning(out, a.workers, seeds=(0, 1), iterations=150, variants=("default", "horizon_8"))
        else:
            learning(out, a.workers)
    if a.what in ("all", "gradient"):
        gradient(out, **({"stages": (120,), "sizes": (16, 64), "batches": 4} if a.quick else {}))
    if a.what in ("all", "world_model"):
        world_model(out, **({"seeds": (0,), "updates": 200} if a.quick else {}))
    if a.what in ("all", "figures"):
        figures(out, Path(a.figures))
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
