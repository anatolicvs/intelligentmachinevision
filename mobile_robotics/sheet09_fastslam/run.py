"""Sheet 09: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet09_fastslam/run.py                     # our solution
  pixi run --frozen -e pora python mobile_robotics/sheet09_fastslam/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pora python mobile_robotics/sheet09_fastslam/run.py --quick             # 5 seeds per part

Parts:
  1. Cross-check: the three tasks in a loop against FastSLAM1 of fundamentals/landmark_slam/fastslam.py (same seed).
  2. Course data (private copy, fastSLAM_framework), N = 100: landmark error against world.dat, with the sheet noise
     and with the noise of the framework stub. The data has no true poses.
  3. Simulated runs with true poses (fundamentals/landmark_slam/simulator.py), N = 100: ATE and landmark error.
The deep lesson fundamentals/landmark_slam/ has the studies (particles, noise, degeneracy, cost, data association).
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

PARTICLES = 100


def cross_check(m, h, seed: int = 0) -> dict:
    landmarks, truth, steps, alpha, R = h.simulate(seed)
    ours = h.run_fastslam(m, steps, len(landmarks), PARTICLES, alpha, R, seed=seed)
    fs = h.fastslam.FastSLAM1(PARTICLES, len(landmarks), alpha=alpha, meas_cov=R, rng=seed)
    est = [fs.step(s.odometry, s.ids, s.z).pose for s in steps]
    p, slots = ours["particles"], fs.id_of_slot[: fs.n_map]
    return {"seed": seed, "steps": len(steps), "particles": PARTICLES,
            "max_abs_diff_final_poses": float(np.abs(p.poses - fs.poses).max()),
            "max_abs_diff_landmark_means": float(np.abs(p.mu[:, slots] - fs.mu[:, : fs.n_map]).max()),
            "max_abs_diff_landmark_covs": float(np.abs(p.sigma[:, slots] - fs.sigma[:, : fs.n_map]).max()),
            "max_abs_diff_estimates": float(np.abs(ours["poses"][1:] - np.array(est)).max())}


def course_part(m, h, seeds: int) -> tuple[dict, dict]:
    landmarks, steps = h.load_course_data()
    out, first = {"steps": len(steps), "readings": int(sum(len(s.ids) for s in steps)), "seeds": seeds,
                  "particles": PARTICLES}, None
    for name, R in (("sheet", h.MEAS_COV_SHEET09), ("framework_stub", h.MEAS_COV_FRAMEWORK)):
        rmse, best, neff, ends, ms = [], [], [], [], []
        for seed in range(seeds):
            o = h.run_fastslam(m, steps, len(landmarks), PARTICLES, h.ALPHA_SHEET09, R, seed=seed)
            rmse.append(h.landmark_rmse(landmarks, o["landmarks"]))
            best.append(h.landmark_rmse(landmarks, o["best_map"][0]))
            neff.append(o["neff_mean"])
            ends.append(o["poses"][-1])
            ms.append(o["ms_per_step"])
            if first is None:
                first = {"title": f"course data, seed 0, sheet noise Q_t = diag(1.0, 0.1), N = {PARTICLES}\n"
                                  f"landmark RMSE {rmse[-1]:.2f} m (no true poses)",
                         "landmarks": landmarks, "est_poses": o["poses"], "particles": o["particles"],
                         "est_landmarks": o["landmarks"], "est_landmark_cov": o["landmark_cov"]}
        ends = np.array(ends)
        out[name] = {"meas_cov_diag": [float(v) for v in np.diag(R)], "landmark_rmse": h.mean_std(rmse),
                     "landmark_rmse_best_particle": h.mean_std(best), "neff_mean": h.mean_std(neff),
                     "end_pose_mean": [float(v) for v in ends.mean(axis=0)],
                     "end_pose_std": [float(v) for v in ends.std(axis=0, ddof=1)] if seeds > 1 else None,
                     "ms_per_step": h.mean_std(ms)}
    return out, first


def sim_part(m, h, seeds: int) -> tuple[dict, dict]:
    ate, rmse, best, neff, ms, first, results_first = [], [], [], [], [], None, None
    for seed in range(seeds):
        landmarks, truth, steps, alpha, R = h.simulate(seed)
        o = h.run_fastslam(m, steps, len(landmarks), PARTICLES, alpha, R, seed=seed)
        ate.append(h.ate(truth, o["poses"]))
        rmse.append(h.landmark_rmse(landmarks, o["landmarks"]))
        best.append(h.landmark_rmse(landmarks, o["best_map"][0]))
        neff.append(o["neff_mean"])
        ms.append(o["ms_per_step"])
        if first is None:
            first = {"title": f"simulated run, seed {seed}, filter noise = simulator noise, N = {PARTICLES}\n"
                              f"ATE {ate[-1]:.2f} m, landmark RMSE {rmse[-1]:.2f} m",
                     "landmarks": landmarks, "true_poses": truth, "est_poses": o["poses"], "particles": o["particles"],
                     "est_landmarks": o["landmarks"], "est_landmark_cov": o["landmark_cov"]}
            results_first = {"seed": seed, "ate": ate[-1], "landmark_rmse": rmse[-1]}
    return {"seeds": seeds, "particles": PARTICLES, "ate": h.mean_std(ate), "landmark_rmse": h.mean_std(rmse),
            "landmark_rmse_best_particle": h.mean_std(best), "neff_mean": h.mean_std(neff),
            "ms_per_step": h.mean_std(ms), "share_ate_above_1m": float(np.mean(np.array(ate) > 1.0)),
            "figure_run": results_first}, first


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    parser.add_argument("--quick", action="store_true", help="5 seeds per part instead of 20 (course) and 50 (simulated)")
    args = parser.parse_args()
    m = course.load(HERE, args.target)
    h = m.helpers
    out = course.figures_dir(HERE, quick=args.quick)
    suffix = "" if course.target_name(args.target) == "solution" else "_exercise"
    course_seeds, sim_seeds = (5, 5) if args.quick else (20, 50)
    t0 = time.perf_counter()

    results = {"target": course.target_name(args.target), "cross_check": cross_check(m, h)}
    c = results["cross_check"]
    print(f"cross-check with FastSLAM1 ({c['steps']} steps, N = {c['particles']}): largest difference "
          f"{max(v for k, v in c.items() if k.startswith('max_abs')):.1e}")
    panels = []
    if h.have_course_data():
        results["course"], panel = course_part(m, h, course_seeds)
        panels.append(panel)
        for name in ("sheet", "framework_stub"):
            r = results["course"][name]
            print(f"course data, {name:15s} Q_t = diag{tuple(r['meas_cov_diag'])}: landmark RMSE "
                  f"{r['landmark_rmse']['mean']:.3f} +- {r['landmark_rmse']['std']:.3f} m over {course_seeds} seeds")
    else:
        results["course"] = {"available": False}
        print("course data: private copy missing, part 2 skipped")
    results["simulated"], panel = sim_part(m, h, sim_seeds)
    panels.append(panel)
    s = results["simulated"]
    print(f"simulated, {sim_seeds} seeds: ATE {s['ate']['mean']:.3f} +- {s['ate']['std']:.3f} m, landmark RMSE "
          f"{s['landmark_rmse']['mean']:.3f} +- {s['landmark_rmse']['std']:.3f} m, {s['ms_per_step']['mean']:.2f} ms per step")
    h.plot_runs(out / f"sheet09_runs{suffix}.png", panels)
    results["seconds"] = time.perf_counter() - t0
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"{results['seconds']:.0f} s. Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
