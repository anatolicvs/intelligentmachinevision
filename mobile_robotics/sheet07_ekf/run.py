"""Sheet 07: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet07_ekf/run.py                     # our solution, 100 seeds
  pixi run --frozen -e pora python mobile_robotics/sheet07_ekf/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pora python mobile_robotics/sheet07_ekf/run.py --quick             # 10 seeds

Parts:
  1. Jacobian check: G_t and H_t against central differences at 1000 random points.
  2. Course data (private copy, kf_framework): the EKF with the sheet noise and with noise fitted to the data.
     The course data has no true poses, so this part reports the innovation statistics (NIS, log likelihood).
  3. Simulated runs with true poses (fundamentals/landmark_slam/simulator.py): error and pose NEES of the EKF
     with the sheet noise, with matched noise, and of the odometry alone, over many seeds.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402

#: Course-data noise grid: scale of the sheet Q (state space) x range variance [m^2].
Q_SCALES = (1.0, 0.1, 0.01, 0.001)
RANGE_VARS = (0.5, 0.1, 0.03, 0.01, 0.003)
#: Odometry-space noise (deck 06 p24 form) for the matched filter on the course data: alpha = scale x sheet 09 alpha.
ALPHA_SCALES = (1.0, 0.3, 0.1, 0.03)
SIM_RANGE_STD = 0.1   # simulator range noise [m]; the matched filter uses range_var = SIM_RANGE_STD^2


def jacobian_check(m, h, n: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    err_g, err_h = 0.0, 0.0
    for _ in range(n):
        x = np.array([rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-np.pi, np.pi)])
        u = np.array([rng.uniform(-1, 1), rng.uniform(0, 2), rng.uniform(-1, 1)])
        lms = rng.uniform(-10, 10, size=(4, 2))
        num_g = h.numerical_jacobian(lambda p: h.motion(p, u), x)
        num_h = h.numerical_jacobian(lambda p: np.hypot(lms[:, 0] - p[0], lms[:, 1] - p[1]), x)
        err_g = max(err_g, float(np.abs(m.motion_jacobian(x, u) - num_g).max()))
        err_h = max(err_h, float(np.abs(m.range_jacobian(x, lms) - num_h).max()))
    return {"points": n, "G_max_abs_err": err_g, "H_max_abs_err": err_h, "eps": 1e-6}


def summarize_run(out: dict) -> dict:
    means, covs = out["means"], out["covs"]
    return {
        "final_mean": [float(v) for v in means[-1]],
        "final_std": [float(v) for v in np.sqrt(np.diag(covs[-1]))],
        "mean_nis_per_reading": float(out["nis"].sum() / out["dof"].sum()),
        "loglik": out["loglik"],
        "readings": int(out["dof"].sum()),
    }


def course_part(m, h) -> dict:
    lms, steps = h.load_course_data()
    t0 = time.perf_counter()
    sheet = h.run_filter(m.prediction_step, m.correction_step, steps, lms)
    seconds = time.perf_counter() - t0
    grid = []
    for qs in Q_SCALES:
        for rv in RANGE_VARS:
            o = h.run_filter(m.prediction_step, m.correction_step, steps, lms, motion_cov=qs * h.MOTION_COV_SHEET07, range_var=rv)
            grid.append({"q_scale": qs, "range_var": rv, **summarize_run(o)})
    matched = []
    for a in ALPHA_SCALES:
        alpha = tuple(float(v) for v in a * np.array(h.models.ALPHA_SHEET09))
        o = h.run_filter(m.prediction_step, m.correction_step, steps, lms, sigma0=1e-6 * np.eye(3), range_var=0.01,
                         motion_cov=lambda mu, u, al=alpha: h.matched_motion_cov(mu, u, al))
        matched.append({"alpha_scale": a, "range_var": 0.01, **summarize_run(o)})
    best = max(matched, key=lambda r: r["loglik"])
    alpha = tuple(float(v) for v in best["alpha_scale"] * np.array(h.models.ALPHA_SHEET09))
    fitted = h.run_filter(m.prediction_step, m.correction_step, steps, lms, sigma0=1e-6 * np.eye(3), range_var=best["range_var"],
                          motion_cov=lambda mu, u: h.matched_motion_cov(mu, u, alpha))
    odo = h.dead_reckoning(steps)
    return {
        "steps": len(steps), "readings": int(sum(len(s.ids) for s in steps)), "landmarks": int(len(lms)),
        "seconds_sheet_run": seconds,
        "sheet_noise": summarize_run(sheet), "dead_reckoning_end": [float(v) for v in odo[-1]],
        "grid": grid, "matched": matched, "best_matched": best,
        "_plot": (lms, odo, [("sheet noise: Q = diag(0.2, 0.2, 0.02), R = 0.5 I, start N(0, I)", sheet),
                             (f"fitted: odometry noise {best['alpha_scale']:g} x sheet 09 alpha, R = 0.01 I", fitted)]),
    }


def study_part(m, h, seeds: int) -> dict:
    variants = {
        "EKF, sheet noise": dict(),
        "EKF, matched noise": dict(sigma0=1e-6 * np.eye(3), range_var=SIM_RANGE_STD ** 2,
                                   motion_cov=lambda mu, u: h.matched_motion_cov(mu, u, h.models.ALPHA_SHEET09)),
    }
    per = {k: {"ate": [], "final_pos_err": [], "heading_rmse": [], "nees_time_mean": [], "nees": []} for k in variants}
    per["odometry only"] = {"ate": [], "final_pos_err": [], "heading_rmse": [], "err": []}
    errs = {k: [] for k in variants}
    t0 = time.perf_counter()
    for seed in range(seeds):
        lms, truth, steps = h.simulate(seed, range_std=SIM_RANGE_STD)
        for name, kw in variants.items():
            out = h.run_filter(m.prediction_step, m.correction_step, steps, lms, **kw)
            e = h.errors(truth, out["means"], out["covs"])
            for k in ("ate", "final_pos_err", "heading_rmse"):
                per[name][k].append(e[k])
            per[name]["nees_time_mean"].append(float(np.mean(e["nees"][1:])))
            per[name]["nees"].append(e["nees"])
            errs[name].append(np.hypot(*(truth[:, :2] - out["means"][:, :2]).T))
        odo = h.dead_reckoning(steps)
        e = h.errors(truth, odo)
        for k in ("ate", "final_pos_err", "heading_rmse"):
            per["odometry only"][k].append(e[k])
        per["odometry only"]["err"].append(np.hypot(*(truth[:, :2] - odo[:, :2]).T))
    seconds = time.perf_counter() - t0
    T = min(len(x) for x in per["EKF, sheet noise"]["nees"])
    band = h.nees_band(3, seeds)
    result = {"seeds": seeds, "common_steps": T - 1, "seconds": seconds, "band_of_mean_nees": list(band),
              "chi2_3_95": h.CHI2_3_95, "filters": {}}
    curves = {}
    for name, d in per.items():
        row = {k: h.mean_std(d[k]) for k in ("ate", "final_pos_err", "heading_rmse")}
        if "nees" in d:
            N = np.array([x[:T] for x in d["nees"]])
            row["nees_time_mean"] = h.mean_std(d["nees_time_mean"])
            row["nees_median_all_steps"] = float(np.median(N[:, 1:]))
            row["share_above_95"] = float(np.mean(N[:, 1:] > h.CHI2_3_95))
            row["mean_nees_last_common_step"] = float(N[:, -1].mean())
            E = np.array([x[:T] for x in errs[name]])
            curves[name] = (N.mean(axis=0), E.mean(axis=0))
        else:
            E = np.array([x[:T] for x in d["err"]])
            curves[name] = (None, E.mean(axis=0))
        result["filters"][name] = row
    result["_plot"] = (curves, band)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    parser.add_argument("--seeds", type=int, default=100, help="simulated runs (default 100)")
    parser.add_argument("--quick", action="store_true", help="10 simulated runs")
    args = parser.parse_args()
    m = course.load(HERE, args.target)
    h = m.helpers
    out = course.figures_dir(HERE, quick=args.quick)
    suffix = "" if course.target_name(args.target) == "solution" else "_exercise"
    seeds = 10 if args.quick else args.seeds

    results = {"target": course.target_name(args.target), "jacobian_check": jacobian_check(m, h)}
    jc = results["jacobian_check"]
    print(f"Jacobians vs central differences at {jc['points']} points: G max error {jc['G_max_abs_err']:.1e}, H max error {jc['H_max_abs_err']:.1e}")

    if h.have_course_data():
        c = course_part(m, h)
        lms, odo, runs = c.pop("_plot")
        h.plot_course_runs(out / f"sheet07_course_run{suffix}.png", lms, runs, odo)
        results["course"] = c
        s = c["sheet_noise"]
        print(f"course data: {c['steps']} steps, {c['readings']} readings. Sheet noise: end {np.round(s['final_mean'], 3)}, "
              f"std {np.round(s['final_std'], 3)}, mean NIS per reading {s['mean_nis_per_reading']:.3f} (1 = consistent)")
        b = c["best_matched"]
        print(f"best fit: alpha x {b['alpha_scale']}, R = {b['range_var']} I: NIS per reading {b['mean_nis_per_reading']:.3f}, "
              f"log likelihood {b['loglik']:.1f} (sheet noise: {s['loglik']:.1f})")
    else:
        results["course"] = {"available": False}
        print("course data: private copy missing, part 2 skipped")

    st = study_part(m, h, seeds)
    curves, band = st.pop("_plot")
    h.plot_study(out / f"sheet07_nees{suffix}.png", curves, band,
                 {k: v["ate"]["mean"] for k, v in st["filters"].items()},
                 title=f"{seeds} simulated runs with true poses, first {st['common_steps']} steps")
    results["study"] = st
    for name, r in st["filters"].items():
        line = f"{name:20s} ATE {r['ate']['mean']:.3f} +- {r['ate']['std']:.3f} m"
        if "nees_time_mean" in r:
            line += f", NEES time mean {r['nees_time_mean']['mean']:.3f} (3 = exact), above 95 % point {100 * r['share_above_95']:.1f} %"
        print(line)
    print(f"band of the mean NEES at one step over {seeds} runs: {band[0]:.2f} to {band[1]:.2f}. {st['seconds']:.1f} s")
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
