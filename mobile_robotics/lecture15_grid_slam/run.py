"""Lecture 15: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/lecture15_grid_slam/run.py --workers 32         # full study
  pixi run --frozen -e pora python mobile_robotics/lecture15_grid_slam/run.py --quick --workers 8  # 3 seeds
  pixi run --frozen -e pora python mobile_robotics/lecture15_grid_slam/run.py --target exercise    # your exercise.py
--quick writes to figures/quick/ (git-ignored), so it never changes the numbers that README.md cites.
Parts:
  1. Task checks: the likelihood ranks the true pose first (Task 1), the scan matcher's basin (Task 3),
     the shape of the improved proposal at three places and its weight against Monte Carlo (Task 4).
  2. The loop study: six filter variants, several particle counts, the same simulated runs for all (paired).
  3. The corridor study: the Gaussian with and without the motion model (deck p26-28 against paper eq. 15-17).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import json
import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402

helpers = course.sibling(HERE / "solution.py", "helpers")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

#: The studies: (world, odometry noise, beams that weigh) -> {variant: particle counts}.
#: Noise "base" is helpers.ALPHA; "x2" doubles each alpha (poor odometry, deck p26). Beams "match": shorter than
#: MATCH_RANGE; "all": every hit, to measure the frontier bias.
STUDIES = {
    ("loop", "base", "match"): {"odometry": (1,), "motion": (10, 30, 100, 300), "motion_neff": (30, 100),
                                "improved": (5, 15, 30), "improved_neff": (1, 5, 15, 30), "improved_deck": (15,)},
    ("loop", "x2", "match"): {"odometry": (1,), "motion": (30, 100, 300), "improved_neff": (1, 5, 15, 30)},
    ("loop", "base", "all"): {"motion": (30,), "improved_neff": (15,)},
    ("corridor", "base", "match"): {"odometry": (1,), "improved_neff": (1, 15), "improved_deck": (1, 15)},
    ("corridor", "base", "all"): {"improved_neff": (15,)},
}
STUDIES_QUICK = {
    ("loop", "base", "match"): {"odometry": (1,), "motion": (10, 100), "improved_neff": (1, 15), "improved_deck": (15,)},
    ("loop", "x2", "match"): {"motion": (100,), "improved_neff": (15,)},
    ("corridor", "base", "match"): {"improved_neff": (15,), "improved_deck": (15,)},
}
NOISE = {"base": helpers.ALPHA, "x2": tuple(2.0 * a for a in helpers.ALPHA)}
FIGURE_SEED = 0
FIGURE_CASES = {("loop", "odometry", 1), ("loop", "motion", 30), ("loop", "improved", 15), ("loop", "improved_neff", 15),
                ("corridor", "improved_neff", 15), ("corridor", "improved_deck", 15)}
COLORS = {"odometry": "0.45", "motion": "#f47230", "motion_neff": "#f2a600", "improved": "#6a4ce2",
          "improved_neff": "#257de0", "improved_deck": "#00b894"}


def world_of(name: str):
    return helpers.loop_world() if name == "loop" else helpers.corridor_world()


# ---------------------------------------------------------------------------------------------------- the studies
def study_job(args) -> dict:
    """One filter run. Returns numbers; for the figure seed also the path, the map and the n_eff trace."""
    target, world_name, noise, beams, variant, n, seed = args
    m = course.load(HERE, target)
    alpha = NOISE[noise]
    run = helpers.simulate_run(world_of(world_name), seed, alpha=alpha)
    main = noise == "base" and beams == "match"
    figure = main and seed == FIGURE_SEED and (world_name, variant, n) in FIGURE_CASES
    match_range = helpers.MATCH_RANGE if beams == "match" else helpers.MAX_RANGE
    o = helpers.run_rbpf(m, run, variant, n, seed=1000 + seed, keep_maps=figure, match_range=match_range, alpha=alpha)
    out = {k: o[k] for k in ("variant", "n_particles", "seed", "steps", "ate", "max_error", "end_error", "success",
                             "occupied_precision", "wall_recall", "resample_count", "failures", "ms_per_step",
                             "closure_step", "mark_step", "hypotheses_at_closure", "memory_at_closure")}
    out.update({"world": world_name, "noise": noise, "beams": beams})
    if main and seed == FIGURE_SEED:
        out["neff"] = o["neff"]
        out["resampled"] = [int(r) for r in o["resampled"]]
    if figure:
        out["path"] = o["path"].tolist()
        out["map"] = o["map"]
    return out


def summarize(rows: list) -> list:
    """Per (world, variant, particles): success rate with a 95 % Wilson interval, error and map statistics."""
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["world"], r["noise"], r["beams"], r["variant"], r["n_particles"]), []).append(r)
    out = []
    for (world, noise, beams, variant, n), rs in sorted(groups.items()):
        k = sum(r["success"] for r in rs)
        out.append({"world": world, "noise": noise, "beams": beams, "variant": variant, "particles": n,
                    "runs": len(rs), "successes": int(k),
                    "success_rate": k / len(rs), "success_ci95": list(helpers.wilson_interval(int(k), len(rs))),
                    "ate": helpers.summary([r["ate"] for r in rs]),
                    "max_error": helpers.summary([r["max_error"] for r in rs]),
                    "end_error": helpers.summary([r["end_error"] for r in rs]),
                    "occupied_precision": helpers.summary([r["occupied_precision"] for r in rs]),
                    "wall_recall": helpers.summary([r["wall_recall"] for r in rs]),
                    "resample_count": helpers.summary([r["resample_count"] for r in rs]),
                    "hypotheses_at_closure": helpers.summary([r["hypotheses_at_closure"] for r in rs]),
                    "memory_at_closure": helpers.summary([r["memory_at_closure"] for r in rs]),
                    "failures": helpers.summary([r["failures"] for r in rs]),
                    "ms_per_step": helpers.summary([r["ms_per_step"] for r in rs]),
                    "steps": rs[0]["steps"]})
    return out


# ---------------------------------------------------------------------------------------------------- task checks
def true_map(run, upto: int) -> np.ndarray:
    """Mapping with the true poses of steps 0..upto (sheet 08)."""
    L = helpers.mapping.helpers.empty_logodds(run.geometry)
    for t in range(upto + 1):
        L = helpers.mapping.integrate_scan(L, run.geometry, run.truth[t], run.ranges[t], run.angles, helpers.MAX_RANGE)
    return L


def task1_check(m, run) -> dict:
    """The likelihood of the scan at the true pose against 6 shifted poses (10 cm, 0.05 rad), in the true map."""
    L = true_map(run, run.steps)
    dist = m.distance_field(L, run.geometry.resolution)
    shifts = np.array([[0.1, 0, 0], [-0.1, 0, 0], [0, 0.1, 0], [0, -0.1, 0], [0, 0, 0.05], [0, 0, -0.05]])
    first, steps = 0, list(range(0, run.steps + 1, 3))
    for t in steps:
        ll = m.scan_log_likelihood(dist, run.geometry, np.vstack([run.truth[t], run.truth[t] + shifts]), run.ranges[t],
                                   run.angles)
        first += int(np.argmax(ll) == 0)
    return {"steps_checked": len(steps), "true_pose_ranked_first": first}


def task3_basin(m, run, seed: int = 0) -> list:
    """Scan matching in the true map from guesses at a fixed distance (random direction) and heading offset."""
    rng = np.random.default_rng(seed)
    L = true_map(run, run.steps)
    rows = []
    for d_xy, d_th in ((0.1, 0.05), (0.2, 0.1), (0.3, 0.15), (0.5, 0.2)):
        ok_n, good_n, errs = 0, 0, []
        for _ in range(40):
            t = int(rng.integers(0, run.steps + 1))
            a = rng.uniform(-np.pi, np.pi)
            guess = run.truth[t] + [d_xy * math.cos(a), d_xy * math.sin(a), d_th * rng.choice([-1.0, 1.0])]
            pose, ok = m.scan_match_pose(L, run.geometry, run.ranges[t], run.angles, guess)
            e = (math.hypot(*(pose[:2] - run.truth[t][:2])), abs(float(helpers.wrap(pose[2] - run.truth[t][2]))))
            ok_n += int(ok)
            good_n += int(ok and e[0] < 0.03 and e[1] < 0.01)
            errs.append(e[0])
        rows.append({"offset_m": d_xy, "offset_rad": d_th, "trials": 40, "ok": ok_n, "within_3cm_and_10mrad": good_n,
                     "median_error_m": float(np.median(errs))})
    return rows


def task4_shapes(m, run, places: dict) -> dict:
    """The improved proposal at three places: its standard deviations against the motion model's (deck p30).

    For each place: the map of the true poses up to the step before, the previous true pose and the odometry.
    Also the weight eta dV against a Monte Carlo estimate of the integral of deck p29 (40,000 motion samples).
    """
    out = {}
    rng = np.random.default_rng(1)
    for name, t in places.items():
        L = true_map(run, t - 1)
        prev, u, z = run.truth[t - 1], run.odometry[t - 1], run.ranges[t]
        guess = helpers.mcl_motion.apply_odometry(prev[None], u)[0]
        rows, cols, sub = helpers.local_window(run.geometry, guess)
        dist = m.distance_field(L[rows, cols], run.geometry.resolution)
        x_star, ok = m.scan_match_pose(L, run.geometry, z, run.angles, guess)
        log_c = float(helpers.log_pose_density(guess[None], u, prev)[0])
        entry = {"step": t, "scan_match_ok": bool(ok), "truth": run.truth[t].tolist()}
        motion = helpers.pf.sample_motion_model(rng, u, np.tile(prev, (40_000, 1)), helpers.ALPHA)
        rel = motion - run.truth[t]
        rel[:, 2] = helpers.wrap(rel[:, 2])                          # headings near +-pi: wrapped differences
        entry["motion_sd"] = rel.std(axis=0).tolist()
        clouds = {"motion": motion[:150]}
        for form, use_motion in (("paper", True), ("deck", False)):
            def log_target(pts, use_motion=use_motion):
                obs = m.scan_log_likelihood(dist, sub, pts, z, run.angles)
                return obs + (helpers.log_pose_density(pts, u, prev) if use_motion else log_c)

            pts, dv = helpers.proposal_points(log_target, x_star)
            mu, cov, log_eta = m.gaussian_from_samples(pts, log_target(pts))
            entry[form] = {"mean_error_m": float(math.hypot(*(mu[:2] - run.truth[t][:2]))),
                           "sd": np.sqrt(np.diag(cov)).tolist(), "log_weight": log_eta + math.log(dv)}
            clouds[form] = np.array([helpers.sample_gaussian(rng, mu, cov) for _ in range(150)])
        ll = m.scan_log_likelihood(dist, sub, motion, z, run.angles)
        w = np.exp(ll - ll.max())
        entry["monte_carlo"] = {"log_weight": float(ll.max() + math.log(w.mean())),
                                "effective_samples": float(w.sum() ** 2 / np.sum(w * w))}
        entry["clouds"] = {k: v.tolist() for k, v in clouds.items()}
        out[name] = entry
    return out


def task5_depletion(m, n: int = 30, steps: int = 40, spreads=(0.1, 0.25, 0.5), trials: int = 200) -> dict:
    """Deck p32-33: resampling with weights that carry no information loses hypotheses.

    N particles, each a different hypothesis (its x coordinate). Each step adds N(0, spread^2) to every log weight,
    then m.resample_if_needed with threshold inf (every step) or 0.5 (n_eff < N/2). We count the distinct
    hypotheses after each step, the share lost at the first resampling, and the steps until one hypothesis is left.
    """
    geo = helpers.GridGeometry((0.0, 0.0), 1.0, (1, 1))
    runs = []
    for spread in spreads:
        for policy, threshold in (("every step", math.inf), ("when n_eff < N/2", 0.5)):
            alive = np.zeros((trials, steps + 1))
            first_loss, single, count = [], [], []
            for k in range(trials):
                rng = np.random.default_rng(10_000 + k)
                ps = helpers.ParticleSet(np.column_stack([np.arange(n, dtype=float), np.zeros(n), np.zeros(n)]),
                                         np.zeros((n, 1, 1)), np.zeros(n), geo)
                alive[k, 0], resamples, one = n, 0, None
                for t in range(1, steps + 1):
                    ps.logw = ps.logw + spread * rng.standard_normal(n)
                    ps, idx = m.resample_if_needed(ps, rng, threshold)
                    resamples += idx is not None
                    alive[k, t] = len(np.unique(ps.poses[:, 0]))
                    if idx is not None and resamples == 1:
                        first_loss.append(1.0 - alive[k, t] / alive[k, t - 1])
                    if one is None and alive[k, t] == 1:
                        one = t
                single.append(one if one is not None else steps + 1)
                count.append(resamples)
            runs.append({"spread": spread, "policy": policy, "alive_mean": alive.mean(axis=0).tolist(),
                         "alive_end": helpers.summary(alive[:, -1]),
                         "loss_at_first_resampling": helpers.summary(first_loss),
                         "steps_to_one_hypothesis": helpers.summary(single),
                         "resample_count": helpers.summary(count)})
    return {"particles": n, "steps": steps, "trials": trials, "figure_spread": 0.25, "runs": runs}


# ---------------------------------------------------------------------------------------------------- figures
def fig_maps(rows, out, suffix):
    run = helpers.simulate_run(helpers.loop_world(), FIGURE_SEED)
    cases = [("odometry", 1, "odometry only (deck p3)"), ("motion", 30, "motion proposal, N = 30"),
             ("improved", 15, "improved proposal, N = 15, resampling every step"),
             ("improved_neff", 15, "improved proposal, N = 15, n_eff < N/2")]
    have = {(r["variant"], r["n_particles"]): r for r in rows if r["world"] == "loop" and "map" in r}
    cases = [c for c in cases if (c[0], c[1]) in have]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    for ax, (variant, n, title) in zip(axes.ravel(), cases):
        r = have[(variant, n)]
        helpers.plot_map(ax, r["map"], run.geometry, f"{title}\nATE {r['ate']:.2f} m, max error {r['max_error']:.2f} m",
                         path=np.array(r["path"]), truth=run.truth, segments=run.world.segments)
    for ax in axes.ravel()[len(cases):]:
        ax.axis("off")
    fig.suptitle(f"Loop world, run seed {FIGURE_SEED}: best particle's map (grey), its path (blue), true path (dotted), "
                 "true walls (red)", fontsize=9)
    helpers.savefig(fig, out / f"l15_maps{suffix}.png")


def fig_study(summary, out, suffix):
    """Success rate and ATE against the number of particles, for the base odometry and for the doubled noise."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), squeeze=False)
    for row, noise in enumerate(("base", "x2")):
        loop = [s for s in summary if s["world"] == "loop" and s["noise"] == noise and s["beams"] == "match"]
        for variant in ("motion", "motion_neff", "improved", "improved_neff", "improved_deck"):
            ss = sorted((s for s in loop if s["variant"] == variant), key=lambda s: s["particles"])
            if not ss:
                continue
            n = [s["particles"] for s in ss]
            rate = [s["success_rate"] for s in ss]
            lo = [s["success_rate"] - s["success_ci95"][0] for s in ss]
            hi = [s["success_ci95"][1] - s["success_rate"] for s in ss]
            mk = "o-" if len(ss) > 1 else "D"
            axes[row, 0].errorbar(n, rate, yerr=[lo, hi], fmt=mk, color=COLORS[variant], capsize=3, label=variant,
                                  lw=1.3)
            axes[row, 1].plot(n, [s["ate"]["median"] for s in ss], mk, color=COLORS[variant], label=variant)
            axes[row, 1].fill_between(n, [s["ate"]["q10"] for s in ss], [s["ate"]["q90"] for s in ss],
                                      color=COLORS[variant], alpha=0.15)
            axes[row, 2].plot(n, [s["occupied_precision"]["median"] for s in ss], mk, color=COLORS[variant],
                              label=variant)
        odo = next((s for s in loop if s["variant"] == "odometry"), None)
        if odo:
            axes[row, 1].axhline(odo["ate"]["median"], color=COLORS["odometry"], ls=":", label="odometry only")
            axes[row, 2].axhline(odo["occupied_precision"]["median"], color=COLORS["odometry"], ls=":",
                                 label="odometry only")
        label = "base odometry noise" if noise == "base" else "odometry noise x 2"
        titles = (f"{label}: max error < {helpers.SUCCESS_MAX_ERROR} m (95 % Wilson interval)",
                  f"{label}: ATE (m), median, band 10-90 %", f"{label}: map precision (median)")
        for ax, title in zip(axes[row], titles):
            ax.set_xscale("log")
            ax.set_xlabel("particles N")
            ax.set_title(title, fontsize=9)
            ax.grid(color="0.88", lw=0.6)
            ax.legend(fontsize=7)
        axes[row, 1].set_yscale("log")
    helpers.savefig(fig, out / f"l15_study{suffix}.png")


def fig_neff(rows, depletion, out, suffix):
    """Left: n_eff / N of three filters on the loop run of the figure seed. Right: the depletion experiment."""
    pick = [r for r in rows if r["world"] == "loop" and r.get("neff") is not None
            and (r["variant"], r["n_particles"]) in (("motion", 30), ("improved", 15), ("improved_neff", 15))]
    pick.sort(key=lambda r: ("motion", "improved", "improved_neff").index(r["variant"]))
    fig = plt.figure(figsize=(15, 6.2))
    grid = fig.add_gridspec(max(len(pick), 1), 2, width_ratios=(2.2, 1.0), hspace=0.55)
    for k, r in enumerate(pick):
        ax = fig.add_subplot(grid[k, 0])
        neff = np.array(r["neff"]) / r["n_particles"]
        ax.plot(np.arange(1, len(neff) + 1), neff, color=COLORS[r["variant"]], lw=1.0)
        res = np.flatnonzero(np.array(r["resampled"])) + 1
        ax.plot(res, np.full(len(res), 1.05), "|", color="0.3", ms=5)
        ax.axhline(0.5, color="0.5", ls=":", lw=0.8)
        ax.axvline(r["mark_step"], color="#ec4647", lw=0.9)
        ax.axvline(r["closure_step"], color="#008a17", lw=0.9)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("n_eff / N", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(f"{r['variant']}, N = {r['n_particles']}: {r['resample_count']} resampling steps (ticks); "
                     "red: end of the smooth corridor; green: loop closure", fontsize=8)
        if k == len(pick) - 1:
            ax.set_xlabel("step", fontsize=8)
    ax = fig.add_subplot(grid[:, 1])
    for e in depletion["runs"]:
        if e["spread"] != depletion["figure_spread"]:
            continue
        col = COLORS["improved"] if e["policy"] == "every step" else COLORS["improved_neff"]
        ax.plot(np.arange(len(e["alive_mean"])), e["alive_mean"], color=col, label=f"resample {e['policy']}")
    ax.set_xlabel("step")
    ax.set_ylabel(f"distinct hypotheses of {depletion['particles']} (mean of {depletion['trials']} trials)")
    ax.set_title(f"depletion: weights without information (log weight noise {depletion['figure_spread']} per step)",
                 fontsize=8)
    ax.grid(color="0.88", lw=0.6)
    ax.legend(fontsize=7)
    helpers.savefig(fig, out / f"l15_neff{suffix}.png")


def fig_proposal(shapes, out, suffix):
    fig, axes = plt.subplots(1, len(shapes), figsize=(5.0 * len(shapes), 5.0), squeeze=False)
    for ax, (name, e) in zip(axes[0], shapes.items()):
        truth = np.array(e["truth"])
        for key, col, label in (("motion", "0.6", "motion model"), ("deck", COLORS["improved_deck"], "deck form"),
                                ("paper", COLORS["improved_neff"], "paper form")):
            c = np.array(e["clouds"][key])
            ax.plot(100 * (c[:, 0] - truth[0]), 100 * (c[:, 1] - truth[1]), ".", ms=3, color=col, label=label,
                    alpha=0.8)
        ax.plot(0, 0, "k+", ms=10, label="true pose")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x - true x [cm]")
        ax.set_ylabel("y - true y [cm]")
        ax.set_title(f"{name} (step {e['step']})", fontsize=9)
        ax.grid(color="0.88", lw=0.6)
        ax.legend(fontsize=7)
    fig.suptitle("150 new poses from each proposal, map of the true poses (compare deck p30)", fontsize=9)
    helpers.savefig(fig, out / f"l15_proposal{suffix}.png")


def fig_corridor(rows, summary, out, suffix):
    run = helpers.simulate_run(helpers.corridor_world(), FIGURE_SEED)
    have = {r["variant"]: r for r in rows if r["world"] == "corridor" and "map" in r}
    fig, axes = plt.subplots(len(have) + 1, 1, figsize=(12, 2.3 * (len(have) + 1)), gridspec_kw={"hspace": 0.55})
    for ax, (variant, r) in zip(axes, sorted(have.items(), reverse=True)):
        form = "paper eq. 15-17 (with the motion model)" if variant == "improved_neff" else "deck p26-28 (motion model = constant)"
        helpers.plot_map(ax, r["map"], run.geometry, f"{form}, N = 15, seed {FIGURE_SEED}: ATE {r['ate']:.2f} m",
                         path=np.array(r["path"]), truth=run.truth, segments=run.world.segments)
    ax = axes[-1]
    cs = [s for s in summary if s["world"] == "corridor"]
    labels = [f"{s['variant']}\nN = {s['particles']}" + ("\nall beams" if s["beams"] == "all" else "") for s in cs]
    ax.bar(range(len(cs)), [s["ate"]["median"] for s in cs],
           color=[COLORS.get(s["variant"], "0.5") for s in cs])
    ax.errorbar(range(len(cs)), [s["ate"]["median"] for s in cs],
                yerr=[[s["ate"]["median"] - s["ate"]["q10"] for s in cs], [s["ate"]["q90"] - s["ate"]["median"] for s in cs]],
                fmt="none", color="0.2", capsize=3)
    ax.set_xticks(range(len(cs)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("ATE (m)")
    ax.set_yscale("log")
    ax.set_title("corridor: median ATE, bars 10-90 %", fontsize=9)
    helpers.savefig(fig, out / f"l15_corridor{suffix}.png")


# ---------------------------------------------------------------------------------------------------- main
def jsonable(rows: list) -> list:
    return [{k: v for k, v in r.items() if k not in ("map", "path")} for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    parser.add_argument("--quick", action="store_true", help="3 seeds and fewer variants; writes figures/quick/")
    parser.add_argument("--workers", type=int, default=1, help="processes for the studies")
    args = parser.parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    out = course.figures_dir(HERE, quick=args.quick)
    suffix = "" if target == "solution" else "_exercise"
    seeds = 3 if args.quick else 20
    t_start = time.perf_counter()
    results = {"target": target, "quick": args.quick, "workers": args.workers, "seeds": seeds,
               "date": datetime.date.today().isoformat(),
               "settings": {"max_range": helpers.MAX_RANGE, "beams": helpers.N_BEAMS, "range_noise": helpers.RANGE_NOISE,
                            "resolution": helpers.RESOLUTION, "alpha": list(helpers.ALPHA), "step": helpers.STEP,
                            "sigma_hit": helpers.SIGMA_HIT, "z_hit": helpers.Z_HIT, "z_rand": helpers.Z_RAND,
                            "proposal_points": helpers.PROPOSAL_SIDE ** 3,
                            "success_max_error": helpers.SUCCESS_MAX_ERROR}}

    print("Task checks", flush=True)
    run0 = helpers.simulate_run(helpers.loop_world(), FIGURE_SEED)
    results["task1"] = task1_check(m, run0)
    results["task3_basin"] = task3_basin(m, run0)
    places = {"corridor with columns": 25, "smooth corridor": 140, "corner": 76}
    shapes = task4_shapes(m, run0, places)
    results["task4_proposal"] = {k: {kk: vv for kk, vv in v.items() if kk != "clouds"} for k, v in shapes.items()}
    results["worlds"] = {name: {"steps": helpers.simulate_run(world_of(name), 0).steps,
                                "closure_step": helpers.simulate_run(world_of(name), 0).closure_step(),
                                "mark_step": helpers.simulate_run(world_of(name), 0).mark_step()}
                         for name in ("loop", "corridor")}

    print("Task 5: depletion", flush=True)
    results["task5_depletion"] = task5_depletion(m, trials=50 if args.quick else 200)
    studies = STUDIES_QUICK if args.quick else STUDIES
    jobs = [(target, world, noise, beams, v, n, s) for (world, noise, beams), study in studies.items()
            for v, ns in study.items() for n in ns for s in range(seeds)]
    jobs.sort(key=lambda j: -j[5] * (7 if j[4].startswith("improved") else 1))   # long runs first
    print(f"Studies: {len(jobs)} runs with {args.workers} workers", flush=True)
    rows = []
    with cf.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for k, r in enumerate(pool.map(study_job, jobs), 1):
            rows.append(r)
            if k % 20 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} runs done ({time.perf_counter() - t_start:.0f} s)", flush=True)
    summary = summarize(rows)
    results["study"] = summary
    results["runs"] = jsonable(rows)
    for s in summary:
        print(f"  {s['world']:8s} {s['noise']:4s} {s['beams']:5s} {s['variant']:14s} N={s['particles']:3d}: "
              f"success {s['successes']}/{s['runs']}, "
              f"ATE median {s['ate']['median']:.3f} m, {s['ms_per_step']['median']:.1f} ms/step", flush=True)

    print("Figures", flush=True)
    fig_maps(rows, out, suffix)
    fig_study(summary, out, suffix)
    fig_neff(rows, results["task5_depletion"], out, suffix)
    fig_proposal(shapes, out, suffix)
    fig_corridor(rows, summary, out, suffix)
    results["seconds_total"] = time.perf_counter() - t_start
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"done in {results['seconds_total']:.0f} s. Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
