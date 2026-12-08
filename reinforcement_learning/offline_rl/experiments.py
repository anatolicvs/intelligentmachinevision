"""The three experiments of the NeurIPS 2020 Offline RL Colab, run headless over seeds. Writes figures and JSON.

Run from reinforcement_learning/:
  pixi run --frozen python -m offline_rl.experiments --workers 8            (about 3 min on 8 cores)
  tools/submit.sh slurms/offline_rl_lab.sh                                  (Slurm, from the repository root)
Outputs: offline_rl/figures/offline_rl_results.json, offline_rl/figures/*.png

Experiment 1 (cell 18): naive FQI, exact backups, data weights from 5 compositions.
Experiment 2 (cell 22): CQL v1 and v2, alpha sweep, weights = optimal-policy visitation (as cell 19 sets them).
Experiment 3 (cell 26): finite datasets of 20 to 2000 transitions, FQI vs CQL, plus return over training iterations.
Notebook settings kept: 4 x 8 maze, smooth 8-D observations, MLP [20, 20], Adam 1e-3, gamma 0.95, 50 / 100 iterations.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
SEEDS = (0, 1, 2, 3, 4)
ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0)
SIZES = (20, 50, 100, 500, 2000)


def _setup(seed):
    import torch

    from . import algorithms as A
    from .gridworld import tutorial_env

    torch.set_num_threads(1)
    env = tutorial_env(seed=seed)
    q_star = A.q_iteration(env, num_itrs=100)
    return env, q_star


def run_one(job):
    """One (experiment, algorithm, setting, seed) run. Returns a flat dict of metrics."""
    import torch

    from . import algorithms as A

    kind, alg, setting, seed = job
    env, q_star = _setup(seed)
    rng = np.random.default_rng(1000 + seed)
    t0 = time.time()
    if kind == "exp1":
        weights = A.dataset_weights(env, q_star, setting, rng)
        torch.manual_seed(seed)
        q = A.fitted_q_iteration(env, A.FCNetwork(env), num_itrs=50, weights=weights, rng=rng)
        curve = None
    elif kind == "exp2":
        variant, alpha = setting
        weights = A.dataset_weights(env, q_star, "optimal", rng)
        torch.manual_seed(seed)
        q = A.conservative_q_iteration(env, A.FCNetwork(env), num_itrs=50, cql_alpha=alpha, weights=weights,
                                       variant=variant, rng=rng)
        curve = None
    elif kind == "exp3":
        composition, size, alpha = setting
        weights = A.dataset_weights(env, q_star, composition, rng)
        data, _ = A.sample_dataset(env, weights, size, rng)
        torch.manual_seed(seed)
        hist = []
        if alg == "fqi":
            q = A.fitted_q_iteration(env, A.FCNetwork(env), num_itrs=100, sampled=True, training_dataset=data,
                                     rng=rng, history=hist)
        else:
            q = A.conservative_q_iteration(env, A.FCNetwork(env), num_itrs=100, sampled=True, cql_alpha=alpha,
                                           training_dataset=data, rng=rng, history=hist)
        opt = A.policy_return(env, A.compute_policy_deterministic(q_star))
        curve = [A.policy_return(env, A.compute_policy_deterministic(h)) / opt for h in hist[4::5]]
    else:
        raise ValueError(kind)
    out = {"kind": kind, "alg": alg, "setting": setting, "seed": seed, "seconds": round(time.time() - t0, 2)}
    out.update(A.overestimation_metrics(env, q, q_star, weights))
    if curve is not None:
        out["normalized_return_every_5_iters"] = curve
    return out


def jobs():
    out = [("exp1", "fqi", c, s) for c in ("optimal", "random", "random+optimal", "mixed", "uniform") for s in SEEDS]
    out += [("exp2", "cql", (v, a), s) for v in ("v1", "v2") for a in ALPHAS for s in SEEDS]
    for comp, size, s in itertools.product(("optimal", "random+optimal"), SIZES, SEEDS):
        out.append(("exp3", "fqi", (comp, size, 0.0), s))
        out.append(("exp3", "cql", (comp, size, 0.1), s))  # alpha 0.1: notebook cell 32
    return out


def summarize(rows):
    def agg(sel, key):
        vals = np.array([r[key] for r in rows if sel(r)], dtype=float)
        return {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=1)), 4), "n": len(vals)}

    keys = ("overestimation_train_dist", "overestimation_learned_policy", "mean_overestimation", "normalized_return")
    s = {"exp1_fqi_by_composition": {}, "exp2_cql_by_variant_alpha": {}, "exp3_by_composition_size": {}}
    for c in ("optimal", "random", "random+optimal", "mixed", "uniform"):
        s["exp1_fqi_by_composition"][c] = {k: agg(lambda r: r["kind"] == "exp1" and r["setting"] == c, k) for k in keys}
    for v, a in itertools.product(("v1", "v2"), ALPHAS):
        s["exp2_cql_by_variant_alpha"][f"{v}_alpha{a}"] = {
            k: agg(lambda r: r["kind"] == "exp2" and tuple(r["setting"]) == (v, a), k) for k in keys}
    for comp, size, alg in itertools.product(("optimal", "random+optimal"), SIZES, ("fqi", "cql")):
        s["exp3_by_composition_size"][f"{comp}_n{size}_{alg}"] = {
            k: agg(lambda r: r["kind"] == "exp3" and r["alg"] == alg and r["setting"][0] == comp
                   and r["setting"][1] == size, k) for k in keys}
    return s


def figures(rows, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from . import algorithms as A
    from .plotting import plot_s_values, plot_sa_values

    FIG.mkdir(parents=True, exist_ok=True)
    # Figure 1: one seed, the pictures of the notebook
    env, q_star = _setup(0)
    rng = np.random.default_rng(1000)
    w = A.dataset_weights(env, q_star, "optimal", rng)
    torch.manual_seed(0)
    q_fqi = A.fitted_q_iteration(env, A.FCNetwork(env), num_itrs=50, weights=w, rng=rng)
    torch.manual_seed(0)
    q_cql = A.conservative_q_iteration(env, A.FCNetwork(env), num_itrs=50, cql_alpha=1.0, weights=w, rng=rng)
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.4), dpi=130)
    plot_s_values(axes[0, 0], env, np.max(q_star, axis=1), "V* (tabular Q-iteration)")
    plot_sa_values(axes[0, 1], env, w, "Data weights: optimal-policy visitation")
    plot_sa_values(axes[0, 2], env, q_fqi - q_star, f"FQI: Q - Q*  (mean {np.mean(q_fqi - q_star):+.2f})")
    plot_sa_values(axes[1, 0], env, q_cql - q_star, f"CQL a=1: Q - Q*  (mean {np.mean(q_cql - q_star):+.2f})")
    plot_sa_values(axes[1, 1], env, A.compute_visitation(env, A.compute_policy_deterministic(q_fqi, 0.1)),
                   "FQI policy visitation")
    plot_sa_values(axes[1, 2], env, A.compute_visitation(env, A.compute_policy_deterministic(q_cql, 0.1)),
                   "CQL policy visitation")
    fig.suptitle("Offline RL gridworld (Colab Exp. 1 and 2, seed 0). Red = low, blue = high.", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "01_gridworld_q_errors_and_visitation.png")
    plt.close(fig)

    # Figure 2: the three experiments over 5 seeds
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), dpi=130)
    comps = list(summary["exp1_fqi_by_composition"])
    m = [summary["exp1_fqi_by_composition"][c]["mean_overestimation"]["mean"] for c in comps]
    e = [summary["exp1_fqi_by_composition"][c]["mean_overestimation"]["std"] for c in comps]
    ax[0].bar(comps, m, yerr=e, color="#dc2626")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_yscale("symlog", linthresh=1.0)
    ax[0].set_ylabel("mean(Q - Q*) over all (s, a), symlog")
    ax[0].set_title("Exp. 1: naive FQI overestimates unseen actions", fontsize=10)
    ax[0].tick_params(axis="x", rotation=20)
    for v, col in (("v1", "#2563eb"), ("v2", "#059669")):
        keyset = [f"{v}_alpha{a}" for a in ALPHAS]
        ov = [summary["exp2_cql_by_variant_alpha"][k]["overestimation_learned_policy"]["mean"] for k in keyset]
        ax[1].plot(ALPHAS, ov, "-o", color=col, label=f"CQL-{v}: Q - Q* under learned policy")
    ax[1].axhline(summary["exp1_fqi_by_composition"]["optimal"]["overestimation_learned_policy"]["mean"], color="#dc2626",
                  ls="--", label="FQI (alpha = 0)")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("cql_alpha")
    ax[1].set_title("Exp. 2: alpha trades overestimation for conservatism", fontsize=10)
    ax[1].legend(fontsize=7.5)
    for comp, ls in (("optimal", "-"), ("random+optimal", "--")):
        for alg, col in (("fqi", "#dc2626"), ("cql", "#2563eb")):
            ys = [summary["exp3_by_composition_size"][f"{comp}_n{n}_{alg}"]["normalized_return"]["mean"] for n in SIZES]
            ax[2].plot(SIZES, ys, ls, marker="o", color=col, label=f"{alg.upper()}, {comp} data")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("dataset size (transitions)")
    ax[2].set_ylabel("return of greedy policy / optimal")
    ax[2].set_ylim(-0.05, 1.05)
    ax[2].set_title("Exp. 3: finite data, 5 seeds", fontsize=10)
    ax[2].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "02_offline_rl_experiments_5_seeds.png")
    plt.close(fig)

    # Figure 3: performance over training iterations (cell 26: long training can degrade)
    fig, axx = plt.subplots(1, 1, figsize=(6.5, 4.2), dpi=130)
    for size, col in ((20, "#7c3aed"), (50, "#2563eb"), (500, "#059669")):
        for alg, ls in (("fqi", "--"), ("cql", "-")):
            curves = np.array([r["normalized_return_every_5_iters"] for r in rows if r["kind"] == "exp3"
                               and r["alg"] == alg and r["setting"][0] == "optimal" and r["setting"][1] == size])
            axx.plot(np.arange(5, 101, 5), curves.mean(axis=0), ls, color=col, label=f"{alg.upper()}, n = {size}")
    axx.set_xlabel("iteration")
    axx.set_ylabel("normalized return (mean of 5 seeds)")
    axx.set_title("Exp. 3: return over training, optimal-policy data", fontsize=10)
    axx.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "03_return_over_training.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--quick", action="store_true", help="1 seed, smallest settings: a smoke test")
    ap.add_argument("--figures-only", action="store_true", help="redraw the figures from offline_rl_results.json")
    args = ap.parse_args()
    if args.figures_only:
        saved = json.loads((FIG / "offline_rl_results.json").read_text())
        figures(saved["rows"], saved["summary"])
        return
    todo = jobs()
    if args.quick:
        todo = [j for j in todo if j[3] == 0 and (j[0] != "exp3" or j[2][1] in (20, 2000))][:8]
    t0 = time.time()
    with Pool(args.workers) as pool:
        rows = pool.map(run_one, todo, chunksize=1)
    summary = summarize(rows) if not args.quick else {}
    FIG.mkdir(parents=True, exist_ok=True)
    out = {"runs": len(rows), "seconds": round(time.time() - t0, 1), "summary": summary, "rows": rows}
    name = "offline_rl_results_quick.json" if args.quick else "offline_rl_results.json"
    (FIG / name).write_text(json.dumps(out, indent=1))
    if not args.quick:
        figures(rows, summary)
    print(json.dumps({"runs": len(rows), "seconds": out["seconds"], "file": str(FIG / name)}))


if __name__ == "__main__":
    main()
