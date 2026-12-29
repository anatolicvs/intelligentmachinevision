"""Experiments of the lesson fundamentals/physics_priors. They write each number that the README quotes.

Run from the repository root:

    pixi run --frozen -e pora python -m fundamentals.physics_priors.experiments              # all, about 5 minutes on 16 cores
    pixi run --frozen -e pora python -m fundamentals.physics_priors.experiments --quick --out /tmp/physics_priors_quick
    pixi run --frozen -e pora python -m fundamentals.physics_priors.experiments --only catalog
    pixi run --frozen -e pora python -m fundamentals.physics_priors.experiments --only figures

Outputs: results/catalog_stats.json, results/physics_priors_results.json, results/curves.json
and figures/0*.png. With --out, each file goes to that folder.

E1  three doors: one prior, four learners, five seeds
E2  the quality of the prior: exact, no friction, 20 % and 50 % too soft
E3  the number of samples
E4  the weight of the physics term in the loss
E5  Lagrangian network against a plain network on a cart with a pole
E6  the same with fewer and with more samples
E7  the Lagrangian network with the force loss in place of the acceleration loss
"""

import argparse
import json
import multiprocessing
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
ROUTE_KINDS = ("black_box", "guided", "encoded", "informed")
LABELS = {"black_box": "black box", "guided": "guided: prior as input", "encoded": "encoded: prior + network",
          "informed": "informed: prior in the loss", "lagrangian": "Lagrangian network"}
COLORS = {"black_box": "#555555", "guided": "#168874", "encoded": "#bd601c", "informed": "#3078db",
          "lagrangian": "#7d6cc4", "truth": "#000000", "prior": "#c05192"}


def pin_threads():
    """One thread for each process. The pool gives the parallelism."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")


def sig(x, digits=4):
    return float(f"{float(x):.{digits}g}")


def stat(values):
    return {"mean": sig(np.mean(values)), "min": sig(np.min(values)), "max": sig(np.max(values))}


# ----------------------------------------------------------------------------- tasks, one process each

def routes_task(task):
    from . import nets, routes

    kind, seed = task["kind"], task["seed"]
    prior = routes.make_prior(task["stiffness_error"], task["damping"])
    params, prior, _ = routes.train(kind, seed, n=task["n"], prior=prior, weight=task["weight"], steps=task["steps"])
    out = routes.evaluate(kind, params, prior)
    out["prior_swap_change"] = routes.prior_swap_change(kind, params, prior)
    out["weights"] = nets.count(params)
    if task.get("curves"):
        theta = np.linspace(-np.pi, np.pi, 121)
        grid = np.column_stack([theta, np.zeros_like(theta)])
        f = routes.field(kind, params, prior)
        out["curve"] = {"acceleration": np.round(f(grid), 4).tolist(),
                        "rollout_theta": np.round(routes.rollout(f, (2.5, 0.0))[::2, 0], 4).tolist()}
    return task["id"], out


def lagrangian_task(task):
    from . import lagrangian, nets

    kind, seed = task["kind"], task["seed"]
    params, last = lagrangian.train(kind, seed, n=task["n"], steps=task["steps"])
    out = lagrangian.evaluate(kind, params)
    out["loss_last_step"] = last
    out["weights"] = nets.count(params) if kind == "black_box" else sum(nets.count(p) for p in params.values())
    if task.get("curves"):
        f = lagrangian.predictor(kind, params)
        q, qd = lagrangian.rollout(f, np.array([0.0, 2.5]), np.zeros(2))
        out["curve"] = {"energy": np.round(lagrangian.energy(q, qd)[::5], 4).tolist()}
        if kind != "black_box":
            terms = lagrangian.recovered_terms(params, points=91)
            out["curve"].update(theta=np.round(terms["theta"], 4).tolist(),
                                m11=np.round(terms["mass"][:, 0, 0], 4).tolist(),
                                m12=np.round(terms["mass"][:, 0, 1], 4).tolist(),
                                m22=np.round(terms["mass"][:, 1, 1], 4).tolist(),
                                potential=np.round(terms["potential"], 4).tolist())
    return task["id"], out


def run_task(task):
    return routes_task(task) if task["family"] == "routes" else lagrangian_task(task)


def plan(quick):
    """The list of trainings. Each entry is one process task."""
    seeds = (0, 1) if quick else (0, 1, 2, 3, 4)
    steps = 800 if quick else 3000
    lag_steps = 600 if quick else 8000
    lag_seeds = (0,) if quick else (0, 1, 2, 3, 4)
    tasks = []

    def routes(tag, kind, seed, n=60, stiffness_error=0.2, damping=0.0, weight=1.0, curves=False):
        tasks.append({"family": "routes", "id": f"{tag}/{kind}/{seed}", "kind": kind, "seed": seed, "n": n,
                      "stiffness_error": stiffness_error, "damping": damping, "weight": weight, "steps": steps,
                      "curves": curves})

    def lagrangian(tag, kind, seed, n=300, curves=False):
        tasks.append({"family": "lagrangian", "id": f"{tag}/{kind}/{seed}", "kind": kind, "seed": seed, "n": n,
                      "steps": lag_steps, "curves": curves})

    for kind in ROUTE_KINDS:
        for seed in seeds:
            routes("e1", kind, seed, curves=seed == 0)
    for name, error, damping in priors():
        for kind in ROUTE_KINDS[1:]:
            for seed in seeds:
                routes(f"e2:{name}", kind, seed, stiffness_error=error, damping=damping)
    for n in sizes(quick):
        for kind in ROUTE_KINDS:
            for seed in seeds:
                routes(f"e3:{n}", kind, seed, n=n)
    for weight in weights(quick):
        for seed in seeds:
            routes(f"e4:{weight}", "informed", seed, weight=weight)
    for kind in ("black_box", "lagrangian"):
        for seed in lag_seeds:
            lagrangian("e5", kind, seed, curves=seed == 0)
        for n in lagrangian_sizes(quick):
            for seed in lag_seeds[:3]:
                lagrangian(f"e6:{n}", kind, seed, n=n)
    for seed in lag_seeds[:3]:
        lagrangian("e7", "lagrangian_inverse", seed)
    # Long tasks first: the pool then ends sooner.
    tasks.sort(key=lambda t: -(t["n"] * t["steps"] * (40 if t["family"] == "lagrangian" and t["kind"] != "black_box" else 1)))
    return tasks, {"seeds": list(seeds), "steps": steps, "lagrangian_steps": lag_steps, "lagrangian_seeds": list(lag_seeds)}


def priors():
    from . import routes

    return (("exact", 0.0, routes.DAMPING), ("no friction", 0.0, 0.0),
            ("20 % too soft, no friction", 0.2, 0.0), ("50 % too soft, no friction", 0.5, 0.0))


def sizes(quick):
    return (8, 60) if quick else (8, 20, 60, 200)


def weights(quick):
    return (0.01, 1.0) if quick else (0.01, 0.1, 1.0, 10.0)


def lagrangian_sizes(quick):
    return (100,) if quick else (30, 100, 1000)


# ----------------------------------------------------------------------------- collect

def group(done, tag, kinds, seeds, keys):
    out = {}
    for kind in kinds:
        rows = [done[f"{tag}/{kind}/{seed}"] for seed in seeds if f"{tag}/{kind}/{seed}" in done]
        out[kind] = {key: stat([r[key] for r in rows]) for key in keys if key in rows[0]}
        out[kind]["runs"] = len(rows)
        out[kind]["weights"] = rows[0]["weights"]
    return out


def collect(done, setup, quick):
    from . import lagrangian, routes

    seeds = setup["seeds"]
    keys = ("rmse_inside", "rmse_outside", "rollout_rmse_rad", "prior_swap_change")
    default_prior = routes.make_prior()
    results = {
        "about": "Numbers of fundamentals/physics_priors/README.md. Made by experiments.py. "
                 "Accelerations in rad/s^2 (pendulum) and in m/s^2 with rad/s^2 (cart with a pole).",
        "quick": bool(quick),
        "config": {
            "pendulum": {"stiffness": routes.K_TRUE, "damping": routes.DAMPING, "noise": routes.NOISE,
                         "train_box": list(routes.TRAIN_BOX), "test_box": list(routes.TEST_BOX),
                         "hidden": list(routes.HIDDEN), "samples": 60, "free_points": 512,
                         "rollout_start": [2.5, 0.0], "rollout_seconds": 5.0},
            "cart_pole": {"m_cart": lagrangian.M_CART, "m_pole": lagrangian.M_POLE, "length": lagrangian.LENGTH,
                          "noise": lagrangian.NOISE, "train_box": lagrangian.TRAIN_BOX,
                          "test_box": lagrangian.TEST_BOX, "hidden": list(lagrangian.HIDDEN), "samples": 300},
            **setup,
        },
    }
    e1 = group(done, "e1", ROUTE_KINDS, seeds, keys)
    results["e1_three_doors"] = {
        "prior": {"stiffness_error": routes.PRIOR_ERROR, "damping": 0.0},
        "prior_alone": {k: sig(v) for k, v in routes.score(routes.prior_field(default_prior)).items()},
        "learners": e1,
        "outside_error_ratio_black_box_to_encoded": sig(e1["black_box"]["rmse_outside"]["mean"]
                                                        / e1["encoded"]["rmse_outside"]["mean"], 3),
    }
    rows = []
    for name, error, damping in priors():
        prior = routes.make_prior(error, damping)
        alone = routes.score(routes.prior_field(prior))
        learners = group(done, f"e2:{name}", ROUTE_KINDS[1:], seeds, keys[:3])
        rows.append({"prior": name, "stiffness_error": error, "damping": damping,
                     "prior_alone": {k: sig(v) for k, v in alone.items()}, "learners": learners})
    results["e2_prior_quality"] = {"rows": rows, "black_box": e1["black_box"]}
    results["e3_data_size"] = {"rows": [{"samples": n, "learners": group(done, f"e3:{n}", ROUTE_KINDS, seeds, keys[:3])}
                                        for n in sizes(quick)]}
    results["e4_loss_weight"] = {"rows": [{"weight": w, **group(done, f"e4:{w}", ("informed",), seeds, keys[:3])["informed"]}
                                          for w in weights(quick)]}

    lag_keys = ("rmse_inside", "rmse_outside", "energy_range_j", "mass_rmse", "potential_rmse_j", "smallest_eigenvalue")
    lag_seeds = setup["lagrangian_seeds"]
    theta = np.linspace(-np.pi, np.pi, 181)
    eig = min(float(np.linalg.eigvalsh(lagrangian.mass_matrix(np.array([0.0, t]))).min()) for t in theta)
    real = lagrangian.energy_range(lambda q, qd, force: lagrangian.closed_form_acceleration(q, qd, force))
    e5 = group(done, "e5", ("black_box", "lagrangian"), lag_seeds, lag_keys)
    results["e5_lagrangian"] = {
        "real_system": {"energy_range_j": sig(real), "smallest_eigenvalue": sig(eig),
                        "energy_at_start_j": sig(lagrangian.energy([0.0, 2.5], [0.0, 0.0])[0])},
        "learners": e5,
        "outside_error_ratio_black_box_to_lagrangian": sig(e5["black_box"]["rmse_outside"]["mean"]
                                                           / e5["lagrangian"]["rmse_outside"]["mean"], 3),
    }
    results["e6_lagrangian_data"] = {"rows": [
        {"samples": n, "learners": group(done, f"e6:{n}", ("black_box", "lagrangian"), lag_seeds[:3], lag_keys)}
        for n in lagrangian_sizes(quick)]}
    results["e7_force_loss"] = group(done, "e7", ("lagrangian_inverse",), lag_seeds[:3], lag_keys)["lagrangian_inverse"]

    grid = np.linspace(-np.pi, np.pi, 121)
    states = np.column_stack([grid, np.zeros_like(grid)])
    truth = routes.rollout(routes.true_field, (2.5, 0.0))
    real_q, real_qd = lagrangian.rollout(lambda q, qd, force: lagrangian.closed_form_acceleration(q, qd, force),
                                         np.array([0.0, 2.5]), np.zeros(2))
    curves = {
        "routes": {"theta": np.round(grid, 4).tolist(),
                   "truth": np.round(routes.true_field(states), 4).tolist(),
                   "prior": np.round(routes.prior_field(default_prior)(states), 4).tolist(),
                   "rollout_t": np.round(np.arange(len(truth))[::2] * 0.01, 3).tolist(),
                   "rollout_truth": np.round(truth[::2, 0], 4).tolist(),
                   "rollout_prior": np.round(routes.rollout(routes.prior_field(default_prior), (2.5, 0.0))[::2, 0], 4).tolist(),
                   "learners": {k: done[f"e1/{k}/0"]["curve"] for k in ROUTE_KINDS}},
        "lagrangian": {"t": np.round(np.arange(len(real_q))[::5] * 0.01, 3).tolist(),
                       "energy_real": np.round(lagrangian.energy(real_q, real_qd)[::5], 4).tolist(),
                       "learners": {k: done[f"e5/{k}/0"]["curve"] for k in ("black_box", "lagrangian")}},
    }
    return results, curves


def machine(host):
    import jax
    import optax

    return {"python": platform.python_version(), "numpy": np.__version__, "jax": jax.__version__,
            "optax": optax.__version__, "machine": platform.machine(), "cpus": os.cpu_count(),
            "slurm_job": os.environ.get("SLURM_JOB_ID", ""), "host": host}


# ----------------------------------------------------------------------------- figures

def figures(results, curves, stats, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    out.mkdir(parents=True, exist_ok=True)
    saved = []

    if stats:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.0, 1.25]})
        years = [y for y in stats["by_year_primary_route"] if 2016 <= int(y) <= 2026]
        bottom = np.zeros(len(years))
        for route, color in (("encoded", COLORS["encoded"]), ("informed", COLORS["informed"]), ("guided", COLORS["guided"])):
            values = np.array([stats["by_year_primary_route"][y][route] for y in years])
            ax.bar(years, values, bottom=bottom, color=color, label=f"physics-{route}")
            bottom += values
        ax.set_ylabel("methods of that year")
        ax.set_title(f"{stats['methods']} methods of the catalog, by year (2016 to 2026)")
        ax.tick_params(axis="x", rotation=60)
        ax.legend(fontsize=8)
        families = [(name, row) for name, row in stats["by_family"].items() if name.startswith("physics-")]
        families.sort(key=lambda item: item[1]["methods"])
        names = [name.split("/")[1].replace("-", " ") for name, _ in families]
        colors = [COLORS[name.split("/")[0][len("physics-"):]] for name, _ in families]
        bx.barh(names, [row["methods"] for _, row in families], color=colors)
        for i, (_, row) in enumerate(families):
            bx.text(row["methods"] + 0.5, i, str(row["methods"]), va="center", fontsize=8)
        bx.set_xlabel("methods in the family file")
        bx.set_title("The 18 families (color: the route of the folder)")
        fig.tight_layout()
        fig.savefig(out / "00_catalog.png", dpi=120)
        plt.close(fig)
        saved.append("00_catalog.png")

    if results and curves:
        from . import routes

        r, e1 = curves["routes"], results["e1_three_doors"]["learners"]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
        ax = axes[0]
        ax.axvspan(-routes.TRAIN_BOX[0], routes.TRAIN_BOX[0], color="#dddddd", label="range of the data")
        ax.plot(r["theta"], r["truth"], color=COLORS["truth"], lw=2.0, label="real pendulum")
        ax.plot(r["theta"], r["prior"], color=COLORS["prior"], lw=1.2, ls="--", label="prior (nominal model)")
        for kind in ROUTE_KINDS:
            ax.plot(r["theta"], r["learners"][kind]["acceleration"], color=COLORS[kind], lw=1.2, label=LABELS[kind])
        ax.set_xlabel("angle (rad), rate 0")
        ax.set_ylabel("acceleration (rad/s$^2$)")
        ax.set_ylim(-16, 16)
        ax.set_title("What each learner says outside the data")
        ax.legend(fontsize=7, loc="upper right")
        ax = axes[1]
        ax.plot(r["rollout_t"], r["rollout_truth"], color=COLORS["truth"], lw=2.0, label="real pendulum")
        for kind in ROUTE_KINDS:
            ax.plot(r["rollout_t"], np.clip(r["learners"][kind]["rollout_theta"], -7, 7), color=COLORS[kind], lw=1.1,
                    label=LABELS[kind])
        ax.set_xlabel("time (s)")
        ax.set_ylabel("angle (rad)")
        ax.set_ylim(-4, 4)
        ax.set_title("A swing from 2.5 rad, seed 0")
        ax = axes[2]
        means = [e1[k]["rmse_outside"]["mean"] for k in ROUTE_KINDS]
        low = [e1[k]["rmse_outside"]["mean"] - e1[k]["rmse_outside"]["min"] for k in ROUTE_KINDS]
        high = [e1[k]["rmse_outside"]["max"] - e1[k]["rmse_outside"]["mean"] for k in ROUTE_KINDS]
        ax.bar(range(4), means, yerr=[low, high], color=[COLORS[k] for k in ROUTE_KINDS], capsize=3)
        ax.axhline(results["e1_three_doors"]["prior_alone"]["rmse_outside"], color=COLORS["prior"], ls="--",
                   label="prior alone")
        ax.set_xticks(range(4), ["black box", "guided", "encoded", "informed"])
        ax.set_ylabel("error outside the data (rad/s$^2$)")
        ax.set_title("Mean of the seeds, bars: smallest and largest")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "01_three_doors.png", dpi=120)
        plt.close(fig)
        saved.append("01_three_doors.png")

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
        ax = axes[0]
        rows = results["e2_prior_quality"]["rows"]
        x = np.arange(len(rows))
        for i, kind in enumerate(ROUTE_KINDS[1:]):
            ax.bar(x + 0.2 * (i - 1), [row["learners"][kind]["rmse_outside"]["mean"] for row in rows], 0.2,
                   color=COLORS[kind], label=LABELS[kind])
        ax.plot(x, [row["prior_alone"]["rmse_outside"] for row in rows], "D", color=COLORS["prior"], label="prior alone")
        ax.axhline(results["e2_prior_quality"]["black_box"]["rmse_outside"]["mean"], color=COLORS["black_box"], ls=":",
                   label="black box")
        ax.set_xticks(x, ["exact", "no friction", "20 % soft", "50 % soft"])
        ax.set_ylabel("error outside the data (rad/s$^2$)")
        ax.set_title("E2: the quality of the prior")
        ax.legend(fontsize=7)
        ax = axes[1]
        rows = results["e3_data_size"]["rows"]
        for kind in ROUTE_KINDS:
            ax.loglog([row["samples"] for row in rows], [row["learners"][kind]["rmse_inside"]["mean"] for row in rows],
                      "o-", color=COLORS[kind], label=LABELS[kind])
        ax.axhline(results["config"]["pendulum"]["noise"], color="gray", ls="--", lw=0.8, label="noise of one sample")
        ax.set_xlabel("samples")
        ax.set_ylabel("error inside the data range (rad/s$^2$)")
        ax.set_title("E3: the number of samples")
        ax.legend(fontsize=7)
        ax = axes[2]
        rows = results["e4_loss_weight"]["rows"]
        ax.loglog([row["weight"] for row in rows], [row["rmse_inside"]["mean"] for row in rows], "o-",
                  color=COLORS["informed"], label="inside the data range")
        ax.loglog([row["weight"] for row in rows], [row["rmse_outside"]["mean"] for row in rows], "s--",
                  color=COLORS["informed"], label="outside")
        ax.set_xlabel("weight of the physics term")
        ax.set_ylabel("error (rad/s$^2$)")
        ax.set_title("E4: how strongly the loss pulls to the prior")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "02_sweeps.png", dpi=120)
        plt.close(fig)
        saved.append("02_sweeps.png")

        from . import lagrangian

        c, e5 = curves["lagrangian"], results["e5_lagrangian"]["learners"]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
        ax = axes[0]
        ax.plot(c["t"], c["energy_real"], color=COLORS["truth"], lw=2.0, label="real system")
        ax.plot(c["t"], c["learners"]["black_box"]["energy"], color=COLORS["black_box"], label="plain network")
        ax.plot(c["t"], c["learners"]["lagrangian"]["energy"], color=COLORS["lagrangian"], label=LABELS["lagrangian"])
        ax.set_xlabel("time (s)")
        ax.set_ylabel("real energy along the rollout (J)")
        ax.set_title("Free swing from 2.5 rad, seed 0")
        ax.legend(fontsize=8)
        ax = axes[1]
        lag = c["learners"]["lagrangian"]
        theta = np.array(lag["theta"])
        ax.plot(theta, lagrangian.M_POLE * lagrangian.LENGTH * np.cos(theta), color=COLORS["truth"], lw=2.0,
                label="real $M_{12}$")
        ax.plot(theta, lag["m12"], color=COLORS["lagrangian"], ls="--", label="learned $M_{12}$")
        ax.plot(theta, -lagrangian.M_POLE * lagrangian.GRAVITY * lagrangian.LENGTH * (np.cos(theta) - 1.0),
                color=COLORS["truth"], lw=2.0, alpha=0.5, label="real $V$ (J)")
        ax.plot(theta, lag["potential"], color=COLORS["informed"], ls="--", label="learned $V$ (J)")
        ax.set_xlabel("pole angle (rad)")
        ax.set_title("What the network learned, seed 0")
        ax.legend(fontsize=7)
        ax = axes[2]
        kinds = ("black_box", "lagrangian")
        x = np.arange(2)
        for i, key in enumerate(("rmse_inside", "rmse_outside")):
            ax.bar(x + 0.2 * (2 * i - 1), [e5[k][key]["mean"] for k in kinds], 0.38,
                   color=[COLORS[k] for k in kinds], alpha=1.0 if i else 0.45,
                   label="outside the data range" if i else "inside the data range")
        ax.set_yscale("log")
        ax.set_xticks(x, ["plain network", "Lagrangian network"])
        ax.set_ylabel("error of the acceleration")
        ax.set_title("E5: mean of the seeds")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "03_lagrangian.png", dpi=120)
        plt.close(fig)
        saved.append("03_lagrangian.png")
    return saved


# ----------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer seeds and steps; use it with --out")
    parser.add_argument("--only", choices=("catalog", "figures"), help="one part only")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--out", help="folder for each output; default: results/ and figures/ of the lesson")
    parser.add_argument("--host", default="", help="public label of the machine, for the results file")
    args = parser.parse_args(argv)
    pin_threads()
    results_dir = Path(args.out) if args.out else RESULTS
    figures_dir = Path(args.out) if args.out else FIGURES
    results_dir.mkdir(parents=True, exist_ok=True)

    from . import catalog

    stats = None
    if catalog.available():
        stats = catalog.counts(catalog.load())
        stats = {"source": "third_party/survey-physics-embedded-robot-learning: exports/papers.csv and bib/",
                 "made_by": "fundamentals/physics_priors/catalog.py, function counts", **stats}
        (results_dir / "catalog_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
        print(f"[catalog] {stats['references']} references, {stats['methods']} methods -> catalog_stats.json")
    elif (RESULTS / "catalog_stats.json").exists():
        stats = json.loads((RESULTS / "catalog_stats.json").read_text())
        print("[catalog] the submodule is missing: the figure uses the saved catalog_stats.json")
    if args.only == "catalog":
        figures(None, None, stats, figures_dir)
        return 0

    if args.only == "figures":
        results = json.loads((results_dir / "physics_priors_results.json").read_text())
        curves = json.loads((results_dir / "curves.json").read_text())
    else:
        start = time.time()
        tasks, setup = plan(args.quick)
        print(f"[run] {len(tasks)} trainings on {args.workers} processes")
        done = {}
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
            for i, (task_id, out) in enumerate(pool.imap_unordered(run_task, tasks), 1):
                done[task_id] = out
                if i % 20 == 0 or i == len(tasks):
                    print(f"[run] {i}/{len(tasks)} after {time.time() - start:.0f} s", flush=True)
        results, curves = collect(done, setup, args.quick)
        results["machine"] = machine(args.host)
        results["seconds_total"] = sig(time.time() - start, 3)
        (results_dir / "physics_priors_results.json").write_text(json.dumps(results, indent=1) + "\n")
        (results_dir / "curves.json").write_text(json.dumps(curves) + "\n")
        print(f"[run] saved {results_dir / 'physics_priors_results.json'}")
    for name in figures(results, curves, stats, figures_dir):
        print(f"[figure] {figures_dir / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
