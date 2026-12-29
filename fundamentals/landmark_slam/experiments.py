"""Experiments of the landmark SLAM lesson: FastSLAM 1.0 against EKF-SLAM with ground truth.

Run from the repository root:
  pixi run --frozen -e pora python -m fundamentals.landmark_slam.experiments --workers 32
  pixi run --frozen -e pora python -m fundamentals.landmark_slam.experiments --quick           # smoke test, 2 min
  pixi run --frozen -e pora python -m fundamentals.landmark_slam.experiments --plot-only       # figures from the JSON

Outputs: figures/landmark_slam_results.json and figures/0*.png in this folder.

| Experiment | Question |
|---|---|
| course | What does the course data say about its own noise? (no true poses: innovation statistics) |
| main | EKF-SLAM against FastSLAM (N = 100): error and consistency over 200 runs |
| noise | How do both filters behave when the motion noise grows? |
| particles | Error, consistency and time against the number of particles N |
| degeneracy | Path degeneracy: distinct ancestors against N and the resampling policy |
| unknown_da | Unknown correspondences: per-particle ML association against EKF nearest neighbour |
| scaling | Time per step against the number of landmarks in the map (serial, after the others) |
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import course_data, metrics, models, simulator
from .ekf_slam import EKFSLAM, EKFSLAMNN, fit_meas_cov, innovation_report
from .fastslam import FastSLAM1, FastSLAM1ML, low_variance_resample, multinomial_resample

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
RESULTS = FIG_DIR / "landmark_slam_results.json"
ALL = ["course", "main", "noise", "particles", "degeneracy", "unknown_da", "scaling"]

SHEET_ALPHA = np.array(models.ALPHA_SHEET09)
LOOP_CFG = dict(waypoints=simulator.LOOP_WAYPOINTS, start_pose=(1.5, 1.5, 0.0), n_landmarks=20)


# ----------------------------------------------------------------- one filter on one run


def build_filter(kind: str, cfg: simulator.SimConfig, seed: int, n: int = 100, policy: str = "always",
                 resampler: str = "sus", capacity: int | None = None):
    rng = np.random.default_rng([seed, 1])  # independent of the simulator stream default_rng(seed)
    common = dict(alpha=cfg.alpha, meas_cov=cfg.meas_cov, init_pose=cfg.start_pose)
    rs = low_variance_resample if resampler == "sus" else multinomial_resample
    if kind == "ekf":
        return EKFSLAM(cfg.n_landmarks, **common)
    if kind == "fs":
        return FastSLAM1(n, cfg.n_landmarks, resample=policy, rng=rng, resampler=rs, **common)
    if kind == "ekf_nn":
        return EKFSLAMNN(capacity, **common)
    if kind == "fs_ml":
        return FastSLAM1ML(n, capacity, resample=policy, rng=rng, resampler=rs, **common)
    raise ValueError(kind)


def run_filter(run: simulator.SimRun, filt, profile: bool = False) -> dict:
    """Run one filter over one simulated run and score it against the ground truth."""
    T = run.T
    ests, times = [], []
    best_k, best_map = None, None
    is_pf = isinstance(filt, FastSLAM1)
    for k, s in enumerate(run.steps):
        last = k == T - 1
        t0 = time.perf_counter()
        if is_pf:
            filt.predict(s.odometry)
            if isinstance(filt, FastSLAM1ML):
                filt.update(None, s.z, true_ids=s.ids)
            else:
                filt.update(s.ids, s.z)
            est = filt.estimate(full=last and not isinstance(filt, FastSLAM1ML))
            if last:
                best_k = filt.best_index()
                if isinstance(filt, FastSLAM1ML):
                    best_map = filt.best_map()
            filt.resample()
        else:
            est = filt.step(s.odometry, s.ids, s.z, full=last and not isinstance(filt, EKFSLAMNN))
        times.append(time.perf_counter() - t0)
        ests.append(est)
    est_poses = np.vstack([run.poses[:1], [e.pose for e in ests]])
    pn = metrics.pose_nees(run.poses[1:], ests)
    out = {
        "T": T,
        "ate": metrics.ate(run.poses, est_poses),
        "pose_nees": pn,
        "pose_nees_mean": float(np.nanmean(pn)) if np.any(np.isfinite(pn)) else float("nan"),
        "pose_nees_final": float(pn[-1]),
        "ms_per_step": 1e3 * float(np.mean(times)),
    }
    if not isinstance(filt, (FastSLAM1ML, EKFSLAMNN)):
        out["lm_rmse"] = metrics.landmark_rmse(run.landmarks, ests[-1].landmarks)
        out["lm_nees_mean"] = float(np.nanmean(metrics.landmark_nees(run.landmarks, ests[-1])))
        out["full_nees"], out["full_dof"] = metrics.full_nees(run.poses[-1], run.landmarks, ests[-1])
    if is_pf:
        parents = filt.parents[-1]
        k_after = int(np.flatnonzero(parents == best_k)[0]) if np.any(parents == best_k) else best_k
        out["ate_best_path"] = metrics.ate(run.poses, filt.particle_path(k_after))
        out["n_resamples"] = filt.n_resamples
        out["distinct_roots_final"] = filt.distinct_roots[-1]
        out["neff_mean_frac"] = float(np.mean(filt.neff_history)) / filt.N
        if profile:
            out["ancestor_profile"] = filt.ancestor_profile()
            out["distinct_roots"] = np.array(filt.distinct_roots)
    if isinstance(filt, (FastSLAM1ML, EKFSLAMNN)):
        if isinstance(filt, FastSLAM1ML):
            est_map, creators = best_map
            n_match, n_wrong = filt.n_match[best_k], filt.n_wrong[best_k]
        else:
            est_map, creators = filt.map()
            n_match, n_wrong = filt.n_match, filt.n_wrong
        seen = np.unique(np.hstack([s.ids for s in run.steps]))
        out.update(_map_scores(run.landmarks[seen], est_map, creators, seen))
        out["wrong_rate"] = float(n_wrong / n_match) if n_match else float("nan")
    return out


def _map_scores(true_lm: np.ndarray, est_lm: np.ndarray, creators: np.ndarray, seen_ids: np.ndarray) -> dict:
    """Map size error, duplicates and the RMSE after an optimal one-to-one matching (Hungarian method)."""
    n_true, n_est = len(true_lm), len(est_lm)
    rmse = float("nan")
    if n_est:
        d = np.linalg.norm(true_lm[:, None, :] - est_lm[None, :, :], axis=2)
        r, c = linear_sum_assignment(d)
        rmse = float(np.sqrt(np.mean(d[r, c] ** 2)))
    distinct_creators = len(set(int(c) for c in creators))
    return {
        "map_size_error": int(n_est - n_true),
        "duplicates": int(n_est - distinct_creators),
        "missed": int(len(set(seen_ids.tolist()) - set(int(c) for c in creators))),
        "map_rmse": rmse,
    }


# ----------------------------------------------------------------- task list


def config_for(exp: str, variant: dict) -> simulator.SimConfig:
    cfg = simulator.SimConfig()
    if exp == "noise":
        cfg = dataclasses.replace(cfg, alpha=tuple(variant["alpha_scale"] * SHEET_ALPHA))
    if exp == "main" and variant.get("controller") == "open":
        cfg = dataclasses.replace(cfg, controller="open")
    if exp == "degeneracy":
        cfg = dataclasses.replace(cfg, **LOOP_CFG)
    if exp == "unknown_da":
        cfg = dataclasses.replace(cfg, n_landmarks=variant["M"], alpha=tuple(variant["alpha_scale"] * SHEET_ALPHA))
    return cfg


def build_tasks(exps: list[str], quick: bool) -> list[tuple]:
    S = 4 if quick else None
    tasks = []

    def add(exp, variant, seeds):
        for seed in range(seeds):
            tasks.append((exp, variant, seed))

    if "course" in exps and course_data.course_data_available():
        for setting in ("sheet", "fitted"):
            add("course", {"kind": "fs", "n": 100, "setting": setting}, S or 50)
    if "main" in exps:
        for v in ({"kind": "ekf"}, {"kind": "fs", "n": 100}, {"kind": "ekf", "controller": "open"}):
            add("main", v, S or 200)
    if "noise" in exps:
        for a in (0.1, 0.3, 1.0, 3.0):
            for v in ({"kind": "ekf"}, {"kind": "fs", "n": 100}):
                add("noise", {**v, "alpha_scale": a}, S or 100)
    if "particles" in exps:
        for n in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
            add("particles", {"kind": "fs", "n": n}, S or 200)
    if "degeneracy" in exps:
        add("degeneracy", {"kind": "ekf"}, S or 100)
        for n in (10, 100, 1000):
            for policy, rs in (("always", "sus"), ("always", "multinomial"), ("neff", "sus")):
                add("degeneracy", {"kind": "fs", "n": n, "policy": policy, "resampler": rs}, S or 100)
    if "unknown_da" in exps:
        for M in (9, 25, 50):
            for a in (1.0, 3.0):
                for v in ({"kind": "ekf_nn"}, {"kind": "fs_ml", "n": 100}, {"kind": "ekf"}, {"kind": "fs", "n": 100}):
                    add("unknown_da", {**v, "M": M, "alpha_scale": a}, S or 100)
    # Expensive tasks first, so that the pool ends evenly.
    cost = {"fs_ml": 50, "fs": 5}
    tasks.sort(key=lambda t: -(cost.get(t[1]["kind"], 1) * t[1].get("n", 1) * t[1].get("M", 9)))
    return tasks


def run_task(task: tuple) -> tuple:
    exp, variant, seed = task
    kind = variant["kind"]
    if exp == "course":
        return task, run_course_fastslam(variant["setting"], seed)
    cfg = config_for(exp, variant)
    run = simulator.simulate(cfg, seed)
    cap = 3 * cfg.n_landmarks + 10
    filt = build_filter(kind, cfg, seed, n=variant.get("n", 100), policy=variant.get("policy", "always"),
                        resampler=variant.get("resampler", "sus"), capacity=cap)
    return task, run_filter(run, filt, profile=(exp == "degeneracy"))


# ----------------------------------------------------------------- course data


def course_settings(steps) -> dict:
    """Noise settings for the course data: the sheet values and the values fitted from the innovations."""
    fitted_R = fit_meas_cov(steps, 9, alpha=tuple(0.1 * SHEET_ALPHA))
    return {"sheet": (tuple(SHEET_ALPHA), models.MEAS_COV_SHEET09), "fitted": (tuple(0.1 * SHEET_ALPHA), fitted_R)}


_COURSE_CACHE: dict = {}


def run_course_fastslam(setting: str, seed: int) -> dict:
    if "data" not in _COURSE_CACHE:
        lms, steps = course_data.load_course()
        _COURSE_CACHE["data"] = (lms, steps, course_settings(steps))
    lms, steps, settings = _COURSE_CACHE["data"]
    alpha, R = settings[setting]
    f = FastSLAM1(100, 9, alpha=alpha, meas_cov=R, rng=np.random.default_rng([seed, 2]))
    est = [f.step(s.odometry, s.ids, s.z) for s in steps]
    return {"lm_rmse": metrics.landmark_rmse(lms, est[-1].landmarks), "end_x": est[-1].pose[0],
            "end_y": est[-1].pose[1], "end_theta": est[-1].pose[2], "distinct_roots_final": f.distinct_roots[-1]}


def course_ekf_study() -> dict:
    """Serial: EKF innovation statistics on the course data. No true poses, but world.dat has the true landmarks."""
    lms, steps = course_data.load_course()
    out = {"steps": len(steps), "readings": int(sum(len(s.ids) for s in steps))}
    rows = []
    fitted = fit_meas_cov(steps, 9, alpha=models.ALPHA_SHEET09)
    for name, alpha, R in (
        ("sheet 09: alpha, Q_t = diag(1.0, 0.1)", models.ALPHA_SHEET09, models.MEAS_COV_SHEET09),
        ("framework stub: Q_t = diag(0.1, 0.1)", models.ALPHA_SHEET09, models.MEAS_COV_FRAMEWORK),
        ("sheet alpha, fitted R", models.ALPHA_SHEET09, fitted),
    ):
        rep = innovation_report(steps, 9, alpha, R)
        e = rep["filter"].estimate()
        rows.append({"setting": name, "range_std": math.sqrt(R[0, 0]), "bearing_std": math.sqrt(R[1, 1]),
                     "mean_nis": rep["mean_nis"], "loglik": rep["loglik"],
                     "lm_rmse": metrics.landmark_rmse(lms, e.landmarks), "end_pose": e.pose.tolist()})
    out["noise_settings"] = rows
    grid = []
    for c in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        alpha = tuple(c * SHEET_ALPHA)
        R = fit_meas_cov(steps, 9, alpha=alpha, iterations=8)
        rep = innovation_report(steps, 9, alpha, R)
        grid.append({"alpha_scale": c, "range_std": math.sqrt(R[0, 0]), "bearing_std": math.sqrt(R[1, 1]),
                     "mean_nis": rep["mean_nis"], "loglik": rep["loglik"],
                     "lm_rmse": metrics.landmark_rmse(lms, rep["filter"].estimate().landmarks)})
    out["alpha_grid"] = grid
    out["n_updates"] = rep["n_updates"]
    return out


# ----------------------------------------------------------------- scaling (serial)


def scaling_study(quick: bool) -> dict:
    """Time per step against the map size. Lawnmower path; sensor range set for about 6 readings per step."""
    M = 200 if quick else 1000
    r_max = 0.45 * math.sqrt(1000 / M)
    cfg = simulator.SimConfig(n_landmarks=M, min_separation=0.0, max_range=r_max, start_pose=(0.3, 0.3, math.pi / 2),
                              waypoints=simulator.lawnmower_waypoints(1.55 * r_max), max_steps=400 if quick else 5000)
    variants = [("ekf", {}), ("fs", {"n": 10}), ("fs", {"n": 100}), ("fs", {"n": 100, "policy": "neff"})]
    out = {"M_world": M, "max_range": r_max, "runs": []}
    for seed in range(1 if quick else 2):
        run = simulator.simulate(cfg, seed)
        out["T"] = run.T
        out["readings_per_step"] = float(np.mean([len(s.ids) for s in run.steps]))
        for kind, kw in variants:
            f = build_filter(kind, cfg, seed, n=kw.get("n", 100), policy=kw.get("policy", "always"))
            sizes, times = [], []
            for s in run.steps:
                t0 = time.perf_counter()
                f.step(s.odometry, s.ids, s.z)
                times.append(time.perf_counter() - t0)
                sizes.append(f.n_map)
            label = kind if kind == "ekf" else f"fs N={kw['n']}" + (" neff" if kw.get("policy") == "neff" else "")
            out["runs"].append({"label": label, "seed": seed, "n_map": sizes, "ms": (1e3 * np.array(times)).tolist(),
                                "n_resamples": getattr(f, "n_resamples", None)})
    # Median time per step in bins of the map size, pooled over seeds.
    edges = np.linspace(0, max(max(r["n_map"]) for r in out["runs"]) + 1, 21)
    out["bins"] = {}
    for label in dict.fromkeys(r["label"] for r in out["runs"]):
        n = np.hstack([r["n_map"] for r in out["runs"] if r["label"] == label])
        ms = np.hstack([r["ms"] for r in out["runs"] if r["label"] == label])
        centers, med = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (n >= a) & (n < b)
            if sel.sum() >= 5:
                centers.append(float(np.median(n[sel])))
                med.append(float(np.median(ms[sel])))
        big = np.array(centers) >= 0.2 * edges[-1]
        slope = float(np.polyfit(np.log(np.array(centers)[big]), np.log(np.array(med)[big]), 1)[0]) if big.sum() > 2 else None
        out["bins"][label] = {"n_map": centers, "median_ms": med, "loglog_slope_upper80pct": slope}
    for r in out["runs"]:  # keep the JSON small
        r["n_map"], r["ms"] = r["n_map"][::10], [round(v, 4) for v in r["ms"][::10]]
    return out


# ----------------------------------------------------------------- aggregation


def vkey(variant: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in variant.items())


def _curve(arrays: list[np.ndarray], fn) -> list:
    """Statistic over runs at each step, up to the shortest run (every run counts at every step)."""
    L = min(len(a) for a in arrays)
    A = np.full((len(arrays), L), np.nan)
    for i, a in enumerate(arrays):
        A[i] = a[:L]
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return fn(A, axis=0).tolist()


def _resample_profile(p: np.ndarray, points: int = 101) -> np.ndarray:
    x = np.linspace(0, 1, len(p))
    return np.interp(np.linspace(0, 1, points), x, p)


SCALARS = ["ate", "ate_best_path", "lm_rmse", "pose_nees_mean", "pose_nees_final", "lm_nees_mean", "full_nees",
           "ms_per_step", "n_resamples", "distinct_roots_final", "neff_mean_frac", "wrong_rate", "map_size_error",
           "duplicates", "missed", "map_rmse", "end_x", "end_y", "end_theta", "T"]


def aggregate(results: list[tuple]) -> dict:
    groups: dict = defaultdict(list)
    for (exp, variant, seed), r in results:
        groups[(exp, vkey(variant))].append((variant, r))
    out: dict = defaultdict(dict)
    for (exp, key), items in sorted(groups.items()):
        variant = items[0][0]
        rs = [r for _, r in items]
        g = {"variant": variant, "runs": len(rs)}
        for s in SCALARS:
            vals = [r[s] for r in rs if s in r]
            if vals:
                g[s] = metrics.mean_std(vals)
        if "full_dof" in rs[0]:
            g["full_dof"] = metrics.mean_std([r["full_dof"] for r in rs])
        if "pose_nees" in rs[0]:
            pn = [r["pose_nees"] for r in rs]
            g["pose_nees_curve_mean"] = _curve(pn, np.nanmean)
            g["pose_nees_curve_median"] = _curve(pn, np.nanmedian)
            fin = np.array([r["pose_nees_final"] for r in rs])
            g["pose_nees_final_share_above_95"] = metrics.share_above(fin, 3)
            g["pose_nees_band_95"] = metrics.nees_band(3, int(np.isfinite(fin).sum())) if np.isfinite(fin).sum() else None
            if "full_nees" in rs[0]:
                above = [r["full_nees"] > _chi2_95(r["full_dof"]) for r in rs if np.isfinite(r["full_nees"])]
                g["full_nees_share_above_95"] = float(np.mean(above)) if above else None  # N = 1: no NEES
        if "ancestor_profile" in rs[0]:
            g["ancestor_profile_mean_101"] = np.mean([_resample_profile(r["ancestor_profile"]) for r in rs], 0).tolist()
            g["distinct_roots_curve_mean"] = _curve([r["distinct_roots"] for r in rs], np.nanmean)
            g["coalescence_step_mean"] = metrics.mean_std(
                [int(np.argmax(r["ancestor_profile"] > 1)) for r in rs])  # first step with > 1 distinct ancestor
        out[exp][key] = g
    return dict(out)


def _chi2_95(dof: int) -> float:
    from scipy import stats

    return float(stats.chi2.ppf(0.95, dof))


def to_json(x):
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_json(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


# ----------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true", help="4 seeds per variant, small scaling world")
    ap.add_argument("--only", default=",".join(ALL), help=f"comma list out of {ALL}")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args(argv)
    out_path = Path(args.out)
    if args.plot_only:
        from .plots import make_figures

        make_figures(json.loads(out_path.read_text()), out_path.parent)
        return
    exps = [e.strip() for e in args.only.split(",") if e.strip()]
    t_start = time.time()
    tasks = build_tasks(exps, args.quick)
    print(f"[experiments] {len(tasks)} tasks on {args.workers} workers: {exps}", flush=True)
    results = []
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run_task, tasks, chunksize=1)):
            results.append(res)
            if (i + 1) % max(1, len(tasks) // 20) == 0:
                print(f"[experiments] {i + 1}/{len(tasks)} tasks, {time.time() - t_start:.0f} s", flush=True)
    summary = aggregate(results)
    if "course" in exps and course_data.course_data_available():
        t0 = time.time()
        summary.setdefault("course", {})["ekf_study"] = course_ekf_study()
        print(f"[experiments] course EKF study {time.time() - t0:.0f} s", flush=True)
    if "scaling" in exps:
        t0 = time.time()
        summary["scaling"] = scaling_study(args.quick)
        print(f"[experiments] scaling study {time.time() - t0:.0f} s", flush=True)
    summary["meta"] = {
        "quick": args.quick, "workers": args.workers, "experiments": exps, "seconds": time.time() - t_start,
        "host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID"), "numpy": np.__version__,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sim_defaults": {"alpha": list(models.ALPHA_SHEET09), "range_std": 0.1, "bearing_std": 0.05, "max_range": 5.0},
    }
    if out_path.exists() and set(exps) != set(ALL):  # partial run: merge into the existing file
        old = json.loads(out_path.read_text())
        old.update(to_json(summary))
        summary = old
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(to_json(summary), indent=1, allow_nan=False))
    print(f"[experiments] wrote {out_path} after {time.time() - t_start:.0f} s", flush=True)
    from .plots import make_figures

    make_figures(json.loads(out_path.read_text()), out_path.parent)
    print_summary(json.loads(out_path.read_text()))


def print_summary(s: dict) -> None:
    def ms(g, k, f="{:.3f}"):
        v = g.get(k)
        return "n/a" if not v or v.get("mean") is None else (f.format(v["mean"]) + " ± " + f.format(v["std"]))

    for exp in ("main", "noise", "particles", "degeneracy", "unknown_da", "course"):
        if exp not in s:
            continue
        print(f"== {exp}")
        for key, g in s[exp].items():
            if key == "ekf_study":
                for row in g["noise_settings"]:
                    print(f"  course EKF {row['setting']}: NIS {row['mean_nis']:.3f}, loglik {row['loglik']:.1f}, lm_rmse {row['lm_rmse']:.3f}")
                continue
            print(f"  {key:55s} runs {g['runs']:3d} | ATE {ms(g, 'ate')} | lm {ms(g, 'lm_rmse')} | "
                  f"NEES {ms(g, 'pose_nees_mean', '{:.2f}')} | wrong {ms(g, 'wrong_rate')} | ms {ms(g, 'ms_per_step', '{:.2f}')}")
    if "scaling" in s:
        for label, b in s["scaling"]["bins"].items():
            print(f"  scaling {label}: slope {b['loglog_slope_upper80pct']}, last bin n={b['n_map'][-1]:.0f}: {b['median_ms'][-1]:.2f} ms")


if __name__ == "__main__":
    main()
