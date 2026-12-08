"""Sheet 09 in one command: FastSLAM 1.0 and EKF-SLAM on the course data, one figure, the numbers.

Run from the repository root (about 5 s):
  pixi run --frozen -e pora python -m fundamentals.landmark_slam.demo                 # course data, sheet 09 noise
  pixi run --frozen -e pora python -m fundamentals.landmark_slam.demo --fitted        # noise fitted to the data
  pixi run --frozen -e pora python -m fundamentals.landmark_slam.demo --sim 0         # simulated run, seed 0

The course data (private, gitignored) has true landmarks (world.dat) but no true poses.
Without the course files the demo uses the simulator. The figure goes to figures/00_<name>.png.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from . import course_data, metrics, models, simulator  # noqa: E402
from .ekf_slam import EKFSLAM, fit_meas_cov, innovation_report  # noqa: E402
from .fastslam import FastSLAM1  # noqa: E402
from .plots import BLUE, ORANGE, TEXT, TEXT2, _save  # noqa: E402

CHI2_2_95 = 5.991  # 95 % ellipse; misc_tools.py:29 uses 2.2789 (about 68 %)


def ellipse(mean, cov, color):
    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    w, h = 2 * np.sqrt(CHI2_2_95 * np.maximum(vals[::-1], 0))
    return Ellipse(mean, w, h, angle=angle, fill=False, color=color, lw=1.2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--particles", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0, help="seed of the particle filter")
    ap.add_argument("--fitted", action="store_true", help="noise fitted to the course data instead of sheet 09")
    ap.add_argument("--sim", type=int, default=None, help="use a simulated run with this seed")
    args = ap.parse_args(argv)

    truth = None
    if args.sim is None and course_data.course_data_available():
        landmarks, steps = course_data.load_course()
        name = "course_run"
        alpha, R = models.ALPHA_SHEET09, models.MEAS_COV_SHEET09
        if args.fitted:
            alpha = tuple(float(a) for a in 0.1 * np.array(models.ALPHA_SHEET09))
            R = fit_meas_cov(steps, 9, alpha=alpha)
            name = "course_run_fitted"
        start = (0.0, 0.0, 0.0)
    else:
        run = simulator.simulate(simulator.SimConfig(), args.sim or 0)
        landmarks, steps, truth = run.landmarks, run.steps, run.poses
        alpha, R, start, name = run.config.alpha, run.config.meas_cov, run.config.start_pose, f"sim_run_{args.sim or 0}"
    M = len(landmarks)
    print(f"[demo] {name}: {len(steps)} steps, {sum(len(s.ids) for s in steps)} readings, {M} landmarks")
    print(f"[demo] alpha {tuple(round(float(a), 4) for a in alpha)}, range std {np.sqrt(R[0, 0]):.3f} m, bearing std {np.sqrt(R[1, 1]):.3f} rad")

    fs = FastSLAM1(args.particles, M, alpha=alpha, meas_cov=R, init_pose=start, rng=args.seed)
    ekf = EKFSLAM(M, alpha=alpha, meas_cov=R, init_pose=start)
    t0 = time.perf_counter()
    for k, s in enumerate(steps):
        fs.predict(s.odometry)
        fs.update(s.ids, s.z)
        if k == len(steps) - 1:
            est_fs, best = fs.estimate(), fs.best_index()
            best_landmarks = (fs.mu[best, : fs.n_map], fs.sigma[best, : fs.n_map], fs.id_of_slot[: fs.n_map])
            cloud = fs.poses.copy()
        fs.resample()
    t_fs = time.perf_counter() - t0
    t0 = time.perf_counter()
    ekf_poses = [np.array(start)] + [ekf.step(s.odometry, s.ids, s.z).pose for s in steps]
    t_ekf = time.perf_counter() - t0
    est_ekf = ekf.estimate()
    k_after = int(np.flatnonzero(fs.parents[-1] == best)[0])
    fs_path = fs.particle_path(k_after)
    rep = innovation_report(steps, M, alpha, R)

    rows = [("EKF-SLAM", est_ekf, np.array(ekf_poses), t_ekf), (f"FastSLAM N={args.particles}", est_fs, fs_path, t_fs)]
    print(f"[demo] {'filter':16s} {'landmark RMSE':>14s} {'end pose (x, y, theta)':>28s} {'ms/step':>8s}" + ("   ATE" if truth is not None else ""))
    for label, est, path, t in rows:
        line = (f"[demo] {label:16s} {metrics.landmark_rmse(landmarks, est.landmarks):14.3f} "
                f"{np.array2string(est.pose, precision=3):>28s} {1e3 * t / len(steps):8.2f}")
        if truth is not None:
            line += f" {metrics.ate(truth, path):6.3f}"
        print(line)
    print(f"[demo] EKF mean NIS {rep['mean_nis']:.3f} over {rep['n_updates']} updates (2.0 for a consistent filter)")
    print(f"[demo] FastSLAM: {fs.n_resamples} resamplings, {fs.distinct_roots[-1]} distinct start particles left, "
          f"ancestors of the final set at 25/50/75 % of the run: {fs.ancestor_profile()[[len(steps) // 4, len(steps) // 2, 3 * len(steps) // 4]].tolist()}")

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    if truth is not None:
        ax.plot(truth[:, 0], truth[:, 1], color=TEXT2, lw=1.2, ls=":", label="true path")
    ax.plot(rows[0][2][:, 0], rows[0][2][:, 1], color=BLUE, lw=1.6, label="EKF-SLAM path (online)")
    ax.plot(fs_path[:, 0], fs_path[:, 1], color=ORANGE, lw=1.6, label="FastSLAM best particle path")
    ax.plot(cloud[:, 0], cloud[:, 1], ".", color=ORANGE, ms=3, label="FastSLAM particles, last step")
    ax.plot(landmarks[:, 0], landmarks[:, 1], "+", color=TEXT, ms=10, mew=1.5, label="true landmarks")
    for j in range(M):
        if np.all(np.isfinite(est_ekf.landmarks[j])):
            ax.add_patch(ellipse(est_ekf.landmarks[j], est_ekf.landmark_cov[j], BLUE))
    for m, P, j in zip(*best_landmarks):
        ax.add_patch(ellipse(m, P, ORANGE))
    ax.set_aspect("equal")
    ax.set_xlim(-1, 11)
    ax.set_ylim(-1, 11)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{name}: 95 % landmark ellipses", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    out = _save(fig, Path(__file__).resolve().parent / "figures" / f"00_{name}.png")
    print(f"[demo] wrote {out}")


if __name__ == "__main__":
    main()
