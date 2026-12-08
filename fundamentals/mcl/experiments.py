"""Multi-seed experiments of the MCL lesson. Writes figures/mcl_results.json and figures/*.png.

Run from the repository root (Slurm: slurms/mcl.sh):
    pixi run --frozen -e pora python -m fundamentals.mcl.experiments --workers 32
    pixi run --frozen -e pora python -m fundamentals.mcl.experiments --workers 4 --quick   # smoke test

Experiments (README section "Measured results"):
    E1 samplers        sheet 04 Ex 1: moments, KS test at 1e4 and 1e6 samples, tails, time per sample
    E2 motion model    sheet 04 Ex 2c banana; sample histogram against the density with and without 1/trans
    E3 sensor models   beam mixture (L07 p11), EM fit (L07 p12-15), likelihood maps of both models
    E4 tracking        start near the truth; RMSE and lost rate vs particles, beam vs likelihood field
    E5 global          start uniform; success rate and steps to converge vs particles; smoothness ablation
    E6 kidnap          teleport the robot; recovery with no / fixed / augmented injection (L09 p65-66)
    E7 clutter         unmapped people; beam vs likelihood field vs beam without p_short
    E8 resampling      4 schemes x {always, n_eff < N/2}: count variance, diversity, Monte Carlo spread, error
    E9 runtime         time per sensor update vs particles and beams; time per resampling vs particles
    E10 lime room      global localization in the Lime room of isaac-sim/lime_lab, with an unmapped cone
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy import stats  # noqa: E402

from fundamentals.mcl import mcl, motion, resampling, sampling, sensor_models  # noqa: E402
from fundamentals.mcl import world as W  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
# Categorical colors in fixed order (validated with the dataviz palette checker, light surface)
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
                     "lines.linewidth": 2.0, "savefig.dpi": 130})

THR = mcl.Thresholds()
KIDNAP_AT, KIDNAP_AT_QUICK = 80, 30


# --- small statistics helpers --------------------------------------------------------------------

def mean_std(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if x.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if x.size > 1 else 0.0, "n": int(x.size)}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95 % Wilson interval of a success rate."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def rate(flags) -> dict:
    flags = [bool(f) for f in flags]
    k, n = sum(flags), len(flags)
    return {"rate": k / max(n, 1), "k": k, "n": n, "ci95": wilson(k, n)}


# --- one filter run (runs in a worker process) ---------------------------------------------------

def run_task(task: dict) -> dict:
    t0 = time.perf_counter()
    sc_kw = dict(task.get("scenario", {}))
    if "scanner" in sc_kw:
        sc_kw["scanner"] = W.Scanner(**sc_kw["scanner"])
    sc = mcl.make_scenario(task["seed"], **sc_kw)
    cfg = mcl.MCLConfig(**task["cfg"])
    r = mcl.run_filter(cfg, sc, task["filter_seed"], task["init"], THR)
    T = len(r["pos_err"])
    warm = 10
    k = sc.kidnap_at
    pre = slice(warm, k) if k is not None else slice(warm, T)
    rs = r["resampled"]
    out = {
        "group": task["group"], "seed": task["seed"], "filter_seed": task["filter_seed"],
        "success": r["success"], "t_converge": r["t_converge"], "lost_end": r["lost_end"],
        "final_err": float(r["pos_err"][-1]),
        "rmse_pos": float(np.sqrt(np.mean(r["pos_err"][pre] ** 2))),
        "rmse_ang_deg": float(np.rad2deg(np.sqrt(np.mean(r["ang_err"][pre] ** 2)))),
        "resample_frac": float(rs.mean()),
        "unique_frac": float(np.mean(r["unique"][rs]) / cfg.n_particles) if rs.any() else 1.0,
        "var_counts_per_n": float(np.mean(r["var_counts"][rs]) / cfg.n_particles) if rs.any() else 0.0,
        "mean_n_eff_frac": float(np.mean(r["n_eff"]) / cfg.n_particles),
        "injected": int(r["n_injected"].sum()), "max_p_inject": float(r["p_inject"].max()),
        "resets": int(r["reset"].sum()),
        "t_step_ms": float(1e3 * np.mean(r["t_motion"] + r["t_sensor"] + r["t_resample"])),
        "t_sensor_ms": float(1e3 * np.mean(r["t_sensor"])),
        "pos_err": np.round(r["pos_err"], 4).tolist(),
        "wall_s": time.perf_counter() - t0, "redraws": sc.redraws,
    }
    if task.get("keep_est"):
        out["est"] = r["est"].tolist()
        out["truth"] = sc.true_poses[1:].tolist()
    if sc.grid_true is not sc.grid_map:
        # share of beams that an unmapped obstacle shortens by more than 0.2 m (clutter level)
        sub = sc.true_poses[1::10]
        zm = np.stack([sc.scanner.expected(sc.grid_map, p) for p in sub])
        zt = np.stack([sc.scanner.expected(sc.grid_true, p) for p in sub])
        out["blocked_beam_frac"] = float(np.mean(zt < zm - 0.2))
    return out


def group_summary(rows: list[dict]) -> dict:
    tc = [r["t_converge"] for r in rows if r["success"] and r["t_converge"] is not None]
    keys = ["rmse_pos", "rmse_ang_deg", "final_err", "resample_frac", "unique_frac", "var_counts_per_n",
            "mean_n_eff_frac", "injected", "max_p_inject", "resets", "t_step_ms", "t_sensor_ms", "blocked_beam_frac"]
    s = {k: mean_std([r.get(k) for r in rows]) for k in keys if any(k in r for r in rows)}
    s["success"] = rate([r["success"] for r in rows])
    s["lost_end"] = rate([r["lost_end"] for r in rows])
    s["t_converge_success"] = {**mean_std(tc), "median": float(np.median(tc)) if tc else None}
    return s


# --- experiment definitions ----------------------------------------------------------------------

def cfg(**kw) -> dict:
    return asdict(mcl.MCLConfig(**kw))


def build_tasks(quick: bool) -> list[dict]:
    seeds = range(3) if quick else range(30)
    T = 60 if quick else 150
    T_glob = 80 if quick else 200
    tasks: list[dict] = []

    def add(group, c, init, scenario, seed_list=seeds, filter_seeds=None, keep_est=False, cost=1.0):
        for s in seed_list:
            for fs in (filter_seeds or [1000 + s]):
                tasks.append({"group": group, "cfg": c, "init": init, "scenario": scenario, "seed": s,
                              "filter_seed": fs, "keep_est": keep_est, "cost": cost})

    # E4 tracking
    for sensor in ("lf", "beam"):
        for n in ((100, 1000) if quick else (100, 300, 1000)):
            add(f"track/{sensor}/N{n}", cfg(n_particles=n, sensor=sensor), "tracking", {"n_steps": T},
                cost=n * (8 if sensor == "beam" else 1) * T)
    # E5 global localization
    for sensor in ("lf", "beam"):
        for n in ((1000, 2000) if quick else (1000, 2000, 5000, 10000)):
            add(f"global/{sensor}/N{n}", cfg(n_particles=n, sensor=sensor), "global", {"n_steps": T_glob},
                cost=n * (8 if sensor == "beam" else 1) * T_glob)
    n_ab = 2000 if quick else 5000
    ablations = {
        "sigma0.1": cfg(n_particles=n_ab, sensor_params={"sigma_hit": 0.1}),
        "sigma0.5": cfg(n_particles=n_ab, sensor_params={"sigma_hit": 0.5}),
        "beams10": cfg(n_particles=n_ab, n_beams=10),
        "beams60": cfg(n_particles=n_ab, n_beams=60),
        "no_map_consistency": cfg(n_particles=n_ab, map_consistent=False),
        "augmented": cfg(n_particles=n_ab, injection="augmented"),
    }
    for name, c in ablations.items():
        add(f"global_ablation/lf/{name}", c, "global", {"n_steps": T_glob}, cost=n_ab * T_glob)
    # E6 kidnapped robot
    k_at = KIDNAP_AT_QUICK if quick else KIDNAP_AT
    for sensor in ("lf", "beam"):
        modes = ("none", "fixed1", "fixed5", "augmented") if sensor == "lf" else ("none", "augmented")
        for mode in modes:
            inj = {"none": {}, "fixed1": {"injection": "fixed", "inject_rate": 0.01},
                   "fixed5": {"injection": "fixed", "inject_rate": 0.05}, "augmented": {"injection": "augmented"}}
            add(f"kidnap/{sensor}/{mode}", cfg(n_particles=2000, sensor=sensor, **inj[mode]), "tracking",
                {"n_steps": T_glob, "kidnap_at": k_at}, cost=2000 * (8 if sensor == "beam" else 1) * T_glob)
    # E7 unmapped obstacles
    models = {"lf": cfg(n_particles=1000, sensor="lf"), "beam": cfg(n_particles=1000, sensor="beam"),
              "beam_noshort": cfg(n_particles=1000, sensor="beam",
                                  sensor_params={"z_hit": 0.9, "z_short": 0.0, "z_max": 0.05, "z_rand": 0.05})}
    for people in ((0, 20) if quick else (0, 10, 20, 40)):
        for name, c in models.items():
            add(f"clutter_track/{name}/P{people}", c, "tracking", {"n_steps": T, "n_people": people},
                cost=1000 * (8 if "beam" in name else 1) * T)
    for name in ("lf", "beam"):
        c = dict(models[name], n_particles=n_ab)
        add(f"clutter_global/{name}/P20", c, "global", {"n_steps": T_glob, "n_people": 20},
            cost=n_ab * (8 if name == "beam" else 1) * T_glob)
    # E8 resampling ablation
    for scheme in resampling.RESAMPLERS:
        for gate in ("always", "neff"):
            c = cfg(n_particles=200, resampler=scheme, gating=gate)
            add(f"resample_track/{scheme}/{gate}", c, "tracking", {"n_steps": T}, cost=200 * T)
            add(f"resample_mc/{scheme}/{gate}", c, "tracking", {"n_steps": T}, seed_list=range(3 if quick else 10),
                filter_seeds=range(5 if quick else 20), keep_est=True, cost=200 * T)
            c5 = cfg(n_particles=n_ab, resampler=scheme, gating=gate)
            add(f"resample_global/{scheme}/{gate}", c5, "global", {"n_steps": T_glob}, cost=n_ab * T_glob)
    # E10 Lime room
    for sensor in ("lf", "beam"):
        for cone in (False, True):
            c = cfg(n_particles=2000, sensor=sensor, n_beams=60)
            add(f"lime/{sensor}/{'cone' if cone else 'nocone'}", c, "global",
                {"world": "lime", "n_steps": T, "cone": cone}, cost=2000 * (12 if sensor == "beam" else 1) * T)
    return tasks


# --- serial experiments (no pool) ----------------------------------------------------------------

def exp_samplers(quick: bool) -> dict:
    rng = np.random.default_rng(1)
    out = {}
    n_big = 200_000 if quick else 1_000_000
    for name, f in sampling.SAMPLERS.items():
        x = f(rng, 0.0, 1.0, n_big)
        small = x[:10_000]
        out[name] = {
            "mean": float(x.mean()), "std": float(x.std()), "excess_kurtosis": float(stats.kurtosis(x)),
            "ks_p_1e4": float(stats.kstest(small, "norm").pvalue), f"ks_p_{n_big:.0e}": float(stats.kstest(x, "norm").pvalue),
            "ks_D_full": float(stats.kstest(x, "norm").statistic),
            "tail_gt_4sigma": float(np.mean(np.abs(x) > 4)), "max_abs": float(np.abs(x).max()),
        }
    out["normal_tail_gt_4sigma"] = float(2 * stats.norm.sf(4))
    out["irwin_hall_tail_gt_4sigma"] = float(2 * (1 - sampling.irwin_hall_cdf(10.0)))
    xs = np.linspace(-6, 6, 120_001)
    out["irwin_hall_max_cdf_gap"] = float(np.abs(sampling.irwin_hall_cdf(xs + 6) - stats.norm.cdf(xs)).max())
    out["rejection_acceptance_theory"] = sampling.rejection_acceptance_rate(5.0)
    _, tries = sampling.sample_distribution(rng, lambda a: sampling.prob_normal(a, 1.0), 5.0,
                                            sampling.prob_normal(0, 1.0), 100_000)
    out["rejection_acceptance_measured"] = 100_000 / tries
    # timing: one sample per call (like the course solution) and vectorized
    timing = {}
    n_loop, n_vec = (2_000, 200_000) if quick else (20_000, 2_000_000)
    scalar = {"twelve_uniforms": sampling.sample_normal_twelve_scalar, "box_muller": sampling.sample_normal_boxmuller_scalar,
              "rejection": sampling.sample_normal_rejection_scalar,
              "numpy_normal": lambda g, m, s: float(g.normal(m, s))}
    for name, f in scalar.items():
        g = np.random.default_rng(2)
        t0 = time.perf_counter()
        for _ in range(n_loop):
            f(g, 0.0, 1.0)
        timing[f"{name}/per_call_us"] = 1e6 * (time.perf_counter() - t0) / n_loop
    vec = dict(sampling.SAMPLERS, numpy_normal=lambda g, m, s, n: g.normal(m, s, n))
    for name, f in vec.items():
        g = np.random.default_rng(3)
        best = math.inf
        for _ in range(3):
            t0 = time.perf_counter()
            f(g, 0.0, 1.0, n_vec)
            best = min(best, time.perf_counter() - t0)
        timing[f"{name}/vectorized_ns"] = 1e9 * best / n_vec
    out["timing"] = timing

    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
    xs = np.linspace(-5, 5, 400)
    g = np.random.default_rng(4)
    for ax, (name, f), col in zip(axes[:3], sampling.SAMPLERS.items(), C):
        x = f(g, 0.0, 1.0, 100_000)
        ax.hist(x, 100, density=True, color=col, alpha=0.75)  # density=True, not normed=True (sheet 04 solution)
        ax.plot(xs, stats.norm.pdf(xs), color=INK, lw=1.2)
        ax.set_title(name.replace("_", " "))
        ax.set_xlim(-5, 5)
    ax = axes[3]
    t = np.linspace(0, 6, 300)
    ax.semilogy(t, 2 * stats.norm.sf(t), color=INK, lw=1.2, label="normal")
    ax.semilogy(t, np.maximum(2 * (1 - sampling.irwin_hall_cdf(t + 6)), 1e-12), color=C[0], label="sum of 12 uniforms")
    ax.set_ylim(1e-10, 1)
    ax.set_xlabel("k (in sigma)")
    ax.set_title("P(|x| > k sigma)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "01_samplers.png")
    plt.close(fig)
    return out


def exp_motion(quick: bool) -> dict:
    out = {}
    rng = np.random.default_rng(5)
    x0 = np.array([2.0, 4.0, 0.0])
    u = np.array([np.pi / 2, 1.0, 0.0])  # sheet 04 Ex 2c: (rot1, rot2, trans) = (pi/2, 0, 1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, alpha, label, col in ((axes[0], motion.ALPHA_SHEET04, "sheet 04: alpha = (0.1, 0.1, 0.01, 0.01)", C[0]),
                                  (axes[0], (0.05, 0.05, 0.01, 0.01), "solution PDF: alpha = (0.05, 0.05, 0.01, 0.01)", C[1])):
        s = motion.sample_motion_model_odometry(rng, np.tile(x0, (5000, 1)), u, alpha)
        ax.plot(s[:, 0], s[:, 1], ".", ms=1.5, color=col, label=label, alpha=0.6)
        out[label] = {"std_x": float(s[:, 0].std()), "std_y": float(s[:, 1].std()), "mean": s.mean(0).tolist()}
    axes[0].plot(*x0[:2], "o", color=INK, ms=8)
    axes[0].set_aspect("equal")
    axes[0].set_title("sheet 04 Ex 2c: 5000 samples")
    axes[0].legend(loc="center", markerscale=6, fontsize=7)
    # consecutive samples, like the solution figure and L06 p26
    p = np.tile(x0, (5000, 1))
    for k, uu in enumerate([[np.pi / 2, 1, 0], [-np.pi / 2, 1, 0], [-np.pi / 2, 3, 0]]):  # solution: 3pi/2 = -pi/2
        p = motion.sample_motion_model_odometry(rng, p, uu, (0.05, 0.05, 0.01, 0.01))
        axes[1].plot(p[:, 0], p[:, 1], ".", ms=1.2, color=C[k], alpha=0.5, label=f"step {k + 1}")
    axes[1].plot(*x0[:2], "o", color=INK, ms=8)
    axes[1].set_aspect("equal")
    axes[1].set_title("consecutive samples (L06 p26)")
    axes[1].legend(markerscale=6)
    # density check: sample histogram vs pose density (with 1/trans) vs slide density (without)
    uu, aa = np.array([0.3, 1.0, 0.2]), (0.1, 0.1, 0.3, 0.05)
    n = 400_000
    s = motion.sample_motion_model_odometry(rng, np.zeros((n, 3)), uu, aa)
    ex, ey = np.arange(-0.4, 2.81, 0.1), np.arange(-1.8, 2.81, 0.1)
    h, _, _ = np.histogram2d(s[:, 0], s[:, 1], [ex, ey])
    step = 0.02
    gx, gy = np.arange(-0.4, 2.8, step) + step / 2, np.arange(-1.8, 2.8, step) + step / 2
    th = np.linspace(-1.2, 2.2, 60)
    X, Y, TH = np.meshgrid(gx, gy, th, indexing="ij")
    pts = np.stack([X, Y, TH], -1).reshape(-1, 3)
    dv = step * step * (th[1] - th[0])
    po, ps = np.zeros_like(h), np.zeros_like(h)
    ix = np.clip(np.digitize(pts[:, 0], ex) - 1, 0, len(ex) - 2)
    iy = np.clip(np.digitize(pts[:, 1], ey) - 1, 0, len(ey) - 2)
    np.add.at(po, (ix, iy), motion.pose_density(pts, uu, np.zeros(3), aa) * dv)
    np.add.at(ps, (ix, iy), motion.motion_model_odometry(pts, uu, np.zeros(3), aa) * dv)
    out["density_check"] = {
        "u": uu.tolist(), "alpha": list(aa), "samples": n,
        "integral_pose_density": float(po.sum()), "integral_slide_density": float(ps.sum()),
        "tv_pose_density": float(0.5 * np.abs(h / n - po / po.sum()).sum()),
        "tv_slide_density": float(0.5 * np.abs(h / n - ps / ps.sum()).sum()),
    }
    # the distance from the start, trans_hat: ours keeps N(1, std), the slide density read as a pose density
    # gives p(t) ~ t N(t; 1, std) because dx' dy' = t dt d(rot1)
    t_hat = np.hypot(s[:, 0], s[:, 1])
    sd = motion.noise_std(uu, aa)[1]
    tg = np.linspace(0.0, 2.4, 400)
    gauss = stats.norm.pdf(tg, uu[1], sd)
    slide_t = tg * gauss / np.trapezoid(tg * gauss, tg)
    out["density_check"]["mean_trans_samples"] = float(t_hat.mean())
    out["density_check"]["mean_trans_if_slide_density_were_a_pose_density"] = float(np.trapezoid(tg * slide_t, tg))
    axes[2].hist(t_hat, 120, range=(0, 2.4), density=True, color=INK2, alpha=0.35, label="samples")
    axes[2].plot(tg, gauss, color=C[0], label="pose density p1 p2 p3 / trans (ours)")
    axes[2].plot(tg, slide_t, color=C[1], label="slide density p1 p2 p3 read as pose density")
    axes[2].set_xlabel("distance from the start, trans_hat (m)")
    axes[2].set_title(f"u = (0.3, 1.0, 0.2), alpha3 = 0.3")
    axes[2].set_ylim(0, 1.7)
    axes[2].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "02_motion_model.png")
    plt.close(fig)
    return out


def exp_sensor(quick: bool) -> dict:
    out = {}
    g = W.office_world()
    bm = sensor_models.BeamModel()
    z = np.linspace(0, 8.0, 2001)
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.2))
    comp = bm.components(z, 3.0) * bm.weights
    axes[0].plot(z, comp @ np.ones(4), color=INK, lw=1.5, label="mixture")
    for k, name in enumerate(["hit", "short", "rand"]):
        axes[0].plot(z, comp[:, [0, 1, 3][k]], color=C[k], lw=1.2, label=name)
    axes[0].bar([8.0], [bm.z_max * 5], width=0.08, color=C[3], label="max (point mass, not to scale)")
    axes[0].set_title("beam model, z_exp = 3 m (L07 p11)")
    axes[0].set_xlabel("z (m)")
    axes[0].legend(fontsize=7)
    # EM fit on simulated scans with unmapped people
    rng = np.random.default_rng(6)
    scanner = W.Scanner()
    poses = g.random_free_poses(rng, 60 if quick else 400, min_clearance=0.3)
    people = W.place_people(rng, g, 25, poses[:, :2], min_path_distance=0.3)
    gt = g.with_obstacles(W.box_mask(g, people, 0.4))
    zz = np.concatenate([scanner.measure(rng, gt, p) for p in poses])
    ze = np.concatenate([scanner.expected(g, p) for p in poses])
    fit, hist = sensor_models.fit_beam_model(zz, ze, sensor_models.BeamModel(0.25, 0.25, 0.25, 0.25, 0.5, 0.3))
    out["em_fit"] = {"readings": int(zz.size), "iterations": len(hist), "z_hit": fit.z_hit, "z_short": fit.z_short,
                     "z_max": fit.z_max, "z_rand": fit.z_rand, "sigma_hit": fit.sigma_hit,
                     "lambda_short": fit.lambda_short, "scanner_sigma": scanner.sigma,
                     "scanner_p_random": scanner.p_random, "people": 25,
                     "share_max_readings": float(np.mean(zz >= scanner.max_range))}
    sel = (ze > 2.8) & (ze < 3.2)
    axes[1].hist(zz[sel], 80, range=(0, 8), density=True, color=C[0], alpha=0.6, label="simulated readings")
    zg = np.linspace(0, 7.99, 800)
    axes[1].plot(zg, fit.prob(zg, 3.0), color=INK, lw=1.2, label="EM fit at z_exp = 3 m")
    axes[1].set_ylim(0, 1.2)
    axes[1].set_title("EM fit, z_exp in 2.8-3.2 m (L07 p14)")
    axes[1].set_xlabel("z (m)")
    axes[1].legend(fontsize=7)
    # likelihood field and likelihood maps
    axes[2].imshow(np.minimum(g.distance_field(), 2.0), origin="lower", extent=g.extent, cmap="Blues_r")
    axes[2].set_title("distance field (L07 p26)")
    truth = np.array([9.0, 3.0, 0.3])
    zs = W.Scanner(sigma=0.05, p_random=0.0).measure(rng, g, truth)
    xs = np.arange(8.2, 11.8, 0.05)
    ys = np.arange(0.4, 3.9, 0.05)
    X, Y = np.meshgrid(xs, ys)
    P = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, truth[2])])
    ang = W.Scanner().angles[::6]
    maps = {}
    for name, m in (("beam", bm), ("lf", sensor_models.LikelihoodFieldModel())):
        ll = m.log_likelihood(g, P, zs[::6], ang).reshape(X.shape)
        maps[name] = ll - ll.max()
        # width of the peak: area within 3 nats of the maximum, in square meters
        out[f"peak_area_m2_{name}"] = float((maps[name] > -3).sum() * 0.05 * 0.05)
        out[f"lik_ratio_truth_vs_0.2m_{name}"] = float(
            m.log_likelihood(g, np.array([truth]), zs[::6], ang)[0]
            - m.log_likelihood(g, np.array([truth + [0.2, 0, 0]]), zs[::6], ang)[0])
    for ax, name, title in ((axes[3], "lf", "likelihood field"), (axes[4], "beam", "beam model")):
        im = ax.imshow(np.maximum(maps[name], -60), origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]),
                       cmap="Blues", vmin=-60, vmax=0)
        ax.plot(*truth[:2], "+", color=C[1], ms=10, mew=2)
        ax.set_title(f"log p(z | x, m) - max, {title}")
        ax.set_xticks([9, 10, 11])
    fig.colorbar(im, ax=axes[4], fraction=0.046, label="nats (clipped at -60)")
    fig.tight_layout()
    fig.savefig(FIG / "03_sensor_models.png")
    plt.close(fig)
    return out


def exp_runtime(quick: bool) -> dict:
    g = W.office_world()
    rng = np.random.default_rng(7)
    scanner = W.Scanner()
    truth = np.array([6.0, 4.9, 0.0])
    z = scanner.measure(rng, g, truth)
    out = {"sensor": [], "resampling": []}
    Ns = (100, 1000) if quick else (100, 300, 1000, 3000, 10000)
    Bs = (10, 30) if quick else (10, 30, 60, 180)
    for sensor in ("lf", "beam"):
        m = sensor_models.SENSOR_MODELS[sensor]()
        for n in Ns:
            P = g.random_free_poses(rng, n)
            for b in Bs:
                idx = np.linspace(0, scanner.n_beams, b, endpoint=False).astype(int)
                reps, times = (2 if n * b > 500_000 else 5), []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    m.log_likelihood(g, P, z[idx], scanner.angles[idx])
                    times.append(time.perf_counter() - t0)
                med = float(np.median(times))
                out["sensor"].append({"sensor": sensor, "N": n, "beams": b, "ms": 1e3 * med,
                                      "us_per_particle_beam": 1e6 * med / (n * b)})
    for n in ((1000, 100_000) if quick else (1000, 10_000, 100_000)):
        w = rng.dirichlet(np.full(n, 0.5))
        for scheme, f in resampling.RESAMPLERS.items():
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                f(rng, w)
                times.append(time.perf_counter() - t0)
            out["resampling"].append({"scheme": scheme, "N": n, "ms": 1e3 * float(np.median(times))})
        if n <= 10_000:
            t0 = time.perf_counter()
            resampling.systematic_loop(rng, w)
            out["resampling"].append({"scheme": "systematic_loop_L09p25", "N": n, "ms": 1e3 * (time.perf_counter() - t0)})

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for k, sensor in enumerate(("lf", "beam")):
        rows = [r for r in out["sensor"] if r["sensor"] == sensor and r["beams"] == 30]
        axes[0].loglog([r["N"] for r in rows], [r["ms"] for r in rows], "o-", color=C[k], label=sensor, ms=5)
        rows = [r for r in out["sensor"] if r["sensor"] == sensor and r["N"] == 1000]
        axes[1].loglog([r["beams"] for r in rows], [r["ms"] for r in rows], "o-", color=C[k], label=sensor, ms=5)
    axes[0].set_xlabel("particles (30 beams)")
    axes[1].set_xlabel("beams (1000 particles)")
    axes[0].set_ylabel("ms per sensor update")
    axes[0].legend()
    axes[0].set_title("sensor update time vs particles")
    axes[1].set_title("sensor update time vs beams")
    fig.tight_layout()
    fig.savefig(FIG / "09_runtime.png")
    plt.close(fig)
    return out


def demo_snapshots(quick: bool) -> dict:
    """Particles of two global-localization runs: one that converges and one that locks on a wrong place."""
    keep = (-1, 0, 9, 39)
    cfg5000 = mcl.MCLConfig(n_particles=5000)
    found: dict = {}
    for seed in range(12 if quick else 24):
        sc = mcl.make_scenario(seed, n_steps=80 if quick else 120)
        r = mcl.run_filter(cfg5000, sc, 1000 + seed, "global", THR, keep_particles_at=keep)
        key = "success" if r["success"] else "failure"
        found.setdefault(key, (seed, sc, r))
        if len(found) == 2:
            break
    fig, axes = plt.subplots(len(found), len(keep), figsize=(14, 2.7 * len(found)), squeeze=False)
    out = {}
    for row, key in enumerate(("success", "failure")):
        if key not in found:
            continue
        seed, sc, r = found[key]
        out[key] = {"seed": seed, "t_converge": r["t_converge"], "final_err": float(r["pos_err"][-1]),
                    "n_eff_frac_step1": float(r["n_eff"][0] / 5000)}
        for col, t in enumerate(keep):
            ax = axes[row, col]
            ax.imshow(sc.grid_map.occ, origin="lower", extent=sc.grid_map.extent, cmap="Greys", vmax=1.5)
            p = r["snapshots"][t]
            ax.plot(p[:, 0], p[:, 1], ".", ms=2.5 if t >= 0 else 0.8, color=C[0], alpha=0.6)
            ax.plot(*sc.true_poses[: t + 2, :2].T, color=C[1], lw=1.2)
            ax.plot(*sc.true_poses[t + 1, :2], "o", mfc="none", mec=C[1], ms=9, mew=1.5)
            label = "start: 5000 particles" if t < 0 else f"after step {t + 1}: error {r['pos_err'][t]:.2f} m"
            ax.set_title(f"seed {seed}, {label}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG / "04_global_localization.png")
    plt.close(fig)
    return out


# --- figures from the pooled runs ----------------------------------------------------------------

def figures_from_groups(G: dict, rows: list[dict]) -> None:
    def get(prefix):
        return {k[len(prefix):]: v for k, v in G.items() if k.startswith(prefix)}

    # global success vs N
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for k, sensor in enumerate(("lf", "beam")):
        g = get(f"global/{sensor}/N")
        ns = sorted(int(n) for n in g)
        r = [g[str(n)]["success"] for n in ns]
        y = [x["rate"] for x in r]
        lo = [x["rate"] - x["ci95"][0] for x in r]
        hi = [x["ci95"][1] - x["rate"] for x in r]
        axes[0].errorbar(ns, y, [lo, hi], fmt="o-", color=C[k], label=sensor, capsize=3, ms=5)
        tc = [g[str(n)]["t_converge_success"]["median"] for n in ns]
        axes[1].plot(ns, [np.nan if v is None else v for v in tc], "o-", color=C[k], label=sensor, ms=5)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("particles")
    axes[0].set_ylabel("success rate (95 % CI)")
    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylabel("median steps to converge")
    axes[0].set_title("global localization")
    axes[1].set_title("successful runs only")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "05_global_localization.png")
    plt.close(fig)

    # kidnap: median error vs time
    fig, ax = plt.subplots(figsize=(7, 3.2))
    modes = ["none", "fixed1", "fixed5", "augmented"]
    for k, mode in enumerate(modes):
        errs = np.array([r["pos_err"] for r in rows if r["group"] == f"kidnap/lf/{mode}"])
        if errs.size == 0:
            continue
        med = np.median(errs, 0)
        ax.semilogy(np.arange(1, len(med) + 1), np.maximum(med, 1e-3), color=C[k], label=f"{mode}")
    k_at = KIDNAP_AT_QUICK if any(len(r["pos_err"]) < 100 for r in rows if r["group"].startswith("kidnap/")) \
        else KIDNAP_AT
    ax.axvline(k_at + 1, color=INK2, lw=1, ls="--")
    ax.text(k_at + 2, 0.012, "kidnap", color=INK2, fontsize=8)
    ax.set_xlabel(f"step (the robot is carried away after step {k_at})")
    ax.set_ylabel("median position error (m)")
    n_seeds = sum(r["group"] == "kidnap/lf/none" for r in rows)
    ax.set_title(f"kidnapped robot, likelihood field, 2000 particles, {n_seeds} seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "06_kidnap.png")
    plt.close(fig)

    # clutter
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for k, name in enumerate(("lf", "beam", "beam_noshort")):
        g = get(f"clutter_track/{name}/P")
        ps = sorted(int(p) for p in g)
        axes[0].plot(ps, [g[str(p)]["rmse_pos"]["mean"] for p in ps], "o-", color=C[k], label=name, ms=5)
    g = get("clutter_track/lf/P")
    ps = sorted(int(p) for p in g)
    blocked = [0.0 if p == 0 else 100 * g[str(p)]["blocked_beam_frac"]["mean"] for p in ps]
    axes[1].plot(ps, blocked, "o-", color=INK2, ms=5)
    axes[0].set_ylabel("tracking RMSE (m)")
    axes[1].set_ylabel("beams shortened by > 0.2 m (%)")
    axes[1].set_title("how much the people block")
    for ax in axes:
        ax.set_xlabel("unmapped people")
    axes[0].legend()
    axes[0].set_title("position tracking with unmapped people")
    fig.tight_layout()
    fig.savefig(FIG / "07_clutter.png")
    plt.close(fig)

    # resampling ablation
    schemes = list(resampling.RESAMPLERS)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.0))
    width = 0.38
    for j, gate in enumerate(("always", "neff")):
        x = np.arange(len(schemes)) + (j - 0.5) * width
        vals = [G[f"resample_track/{s}/{gate}"] for s in schemes]
        kw = dict(width=width - 0.03, color=[C[i] for i in range(4)], hatch=None if gate == "always" else "//",
                  edgecolor="white", label=gate)
        axes[0].bar(x, [v["var_counts_per_n"]["mean"] for v in vals], **kw)
        axes[1].bar(x, [v["unique_frac"]["mean"] for v in vals], **kw)
        mc = [G[f"resample_mc/{s}/{gate}"]["mc_std_m"]["mean"] for s in schemes]
        axes[2].bar(x, mc, **kw)
        axes[3].bar(x, [G[f"resample_global/{s}/{gate}"]["success"]["rate"] for s in schemes], **kw)
    for ax, t in zip(axes, ["count variance / N at a resampling", "distinct parents / N",
                            "Monte Carlo std of the estimate (m)", "global success (5000 particles)"]):
        ax.set_xticks(range(len(schemes)), ["multin.", "strat.", "system.", "resid."])
        ax.set_title(t)
    axes[0].legend(["always", "n_eff < N/2 (hatched)"], fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "08_resampling.png")
    plt.close(fig)


def mc_spread(rows: list[dict]) -> dict:
    """Monte Carlo spread of the estimate: same world, different filter seeds (resampling noise)."""
    out = {}
    groups = sorted({r["group"] for r in rows if r["group"].startswith("resample_mc/")})
    for gname in groups:
        per_world = []
        for s in sorted({r["seed"] for r in rows if r["group"] == gname}):
            est = np.array([r["est"] for r in rows if r["group"] == gname and r["seed"] == s])  # (F, T, 3)
            var_xy = est[:, 10:, :2].var(axis=0, ddof=1).sum(axis=1)  # per step
            per_world.append(float(np.sqrt(var_xy.mean())))
        out[gname] = {"mc_std_m": mean_std(per_world), "worlds": len(per_world)}
    return out


def main() -> None:
    global FIG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 seeds, fewer settings")
    ap.add_argument("--out", type=Path, default=FIG / "mcl_results.json", help="quick runs: figures/quick/")
    args = ap.parse_args()
    if args.quick:
        FIG = FIG / "quick"
        if args.out == ap.get_default("out"):
            args.out = FIG / "mcl_results_quick.json"
    FIG.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    meta = {"host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID"), "workers": args.workers,
            "quick": args.quick, "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
            "date": time.strftime("%Y-%m-%d %H:%M:%S"), "thresholds": asdict(THR)}
    results: dict = {"meta": meta}

    # serial parts first, on a quiet node: the timing numbers need it
    for name, f in (("E9_runtime", exp_runtime), ("E1_samplers", exp_samplers), ("E2_motion", exp_motion),
                    ("E3_sensor", exp_sensor), ("demo_global_snapshots", demo_snapshots)):
        t0 = time.time()
        results[name] = f(args.quick)
        print(f"[mcl] {name} done in {time.time() - t0:.1f} s", flush=True)

    tasks = build_tasks(args.quick)
    tasks.sort(key=lambda t: -t["cost"])  # long runs first for a better load balance
    print(f"[mcl] {len(tasks)} filter runs on {args.workers} workers", flush=True)
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(run_task, tasks, chunksize=1)):
            rows.append(row)
            if (i + 1) % max(1, len(tasks) // 20) == 0:
                print(f"[mcl] {i + 1}/{len(tasks)} runs, {time.time() - t0:.0f} s", flush=True)
    groups: dict = {}
    for gname in sorted({r["group"] for r in rows}):
        groups[gname] = group_summary([r for r in rows if r["group"] == gname])
    for gname, v in mc_spread(rows).items():
        groups[gname].update(v)
    results["groups"] = groups
    results["redraws_total"] = int(sum(r["redraws"] for r in rows))
    results["cpu_seconds_pool"] = float(sum(r["wall_s"] for r in rows))
    figures_from_groups(groups, rows)

    # Lime room figure: map and the success table in the JSON
    lg = W.lime_room_world(True)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(lg.occ, origin="lower", extent=lg.extent, cmap="Greys", vmax=1.5)
    route = np.array(W.lime_route() + [W.lime_route()[0]])
    ax.plot(route[:, 0], route[:, 1], "o-", color=C[0], ms=3, lw=1.2, label="SLAM tour route")
    ax.plot(1.2, -0.3, "s", color=C[1], ms=7, label="cone (unmapped)")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Lime room (isaac-sim/lime_lab)")
    fig.tight_layout()
    fig.savefig(FIG / "10_lime_room.png")
    plt.close(fig)

    results["meta"]["wall_seconds"] = time.time() - t_start
    args.out.write_text(json.dumps(results, indent=1))
    print(f"[mcl] wrote {args.out} after {time.time() - t_start:.0f} s", flush=True)
    for gname, s in groups.items():
        line = f"{gname:42s} success {s['success']['rate']:.2f} lost {s['lost_end']['rate']:.2f}"
        if s.get("rmse_pos", {}).get("mean") is not None:
            line += f" rmse {s['rmse_pos']['mean']:.3f}+-{s['rmse_pos']['std']:.3f} m"
        if s["t_converge_success"]["median"] is not None:
            line += f" t_conv median {s['t_converge_success']['median']:.0f}"
        if "mc_std_m" in s:
            line += f" mc_std {s['mc_std_m']['mean']:.4f} m"
        print(line, flush=True)


if __name__ == "__main__":
    main()
