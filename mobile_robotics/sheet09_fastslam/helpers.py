"""Sheet 09, FastSLAM: code that is not a task (ours). Particle set, data, the filter loop, simulator, metrics, plots.

exercise.py and solution.py load this module with course.sibling(__file__, "helpers").
The deep lesson fundamentals/landmark_slam/ holds the full FastSLAM 1.0 class and its studies. This file reuses it:
  load_course                  fundamentals/landmark_slam/course_data.py:102 (Python 3 port of read_data.py)
  ALPHA_SHEET09, MEAS_COV_*    fundamentals/landmark_slam/models.py:22-26
  simulate, SimConfig          fundamentals/landmark_slam/simulator.py:123, :47
  ate, landmark_rmse, mean_std fundamentals/landmark_slam/metrics.py
  particle_pose_moments        fundamentals/landmark_slam/fastslam.py:67
  FastSLAM1                    fundamentals/landmark_slam/fastslam.py:77 (reference for the cross-check in run.py)
  ellipse (95 %)               fundamentals/landmark_slam/demo.py:33
"""

from __future__ import annotations

import pathlib
import sys
import time
from dataclasses import dataclass

import numpy as np

_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from fundamentals.landmark_slam import course_data, fastslam, metrics, models, simulator  # noqa: E402
from mobile_robotics import course  # noqa: E402

#: Sheet 09 eq. (1): motion noise (alpha_1..alpha_4); standard deviations grow linearly with the motion (deck 06 p24).
ALPHA_SHEET09 = models.ALPHA_SHEET09
#: Sheet 09 eq. (2): measurement noise, called Q_t on the sheet: variances of range [m^2] and bearing [rad^2].
MEAS_COV_SHEET09 = models.MEAS_COV_SHEET09
#: The framework stub sets another value (fastSLAM_framework/code/fastslam.py:102-103).
MEAS_COV_FRAMEWORK = models.MEAS_COV_FRAMEWORK
Step = course_data.Step


@dataclass
class Particles:
    """N particles, each with a pose and one 2x2 EKF per landmark (deck 14 p20). Landmarks by 0-based id.

    poses (N, 3); mu (N, M, 2) landmark means; sigma (N, M, 2, 2) landmark covariances;
    seen (M,) landmark j has a mean (with known correspondences all particles see j at the same step);
    logw (N,) log weights, up to a constant.
    """

    poses: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    seen: np.ndarray
    logw: np.ndarray

    @property
    def n(self) -> int:
        return len(self.poses)

    def copy(self) -> "Particles":
        return Particles(self.poses.copy(), self.mu.copy(), self.sigma.copy(), self.seen.copy(), self.logw.copy())


def new_particles(n_particles: int, n_landmarks: int, pose=(0.0, 0.0, 0.0)) -> Particles:
    """All particles at the same known start pose, no landmark seen, equal weights (fastslam.py:12-50)."""
    return Particles(np.tile(np.asarray(pose, dtype=float), (n_particles, 1)), np.zeros((n_particles, n_landmarks, 2)),
                     np.zeros((n_particles, n_landmarks, 2, 2)), np.zeros(n_landmarks, dtype=bool), np.zeros(n_particles))


def normalized_weights(logw) -> np.ndarray:
    """Weights that sum to 1. The same formula as fastslam.py:62 (`_normalized`), so both filters draw alike."""
    logw = np.asarray(logw, dtype=float)
    w = np.exp(logw - logw.max())
    return w / w.sum()


# ---------------------------------------------------------------- data
def course_data_dir() -> pathlib.Path:
    return course.data_file("fastSLAM_framework", "world.dat").parent


def have_course_data() -> bool:
    return course_data.course_data_available(course_data_dir())


def load_course_data():
    """Landmarks (9, 2) in id order and the 331 steps with 0-based ids (private copy)."""
    return course_data.load_course(course_data_dir())


def simulate(seed: int, n_landmarks: int = 9, alpha_scale: float = 1.0):
    """A course-like run with true poses: landmarks (M, 2), true poses (T+1, 3), steps, the simulator noise.

    Defaults of fundamentals/landmark_slam/simulator.py: 9 random landmarks, a path of about 32 m, readings below 5 m,
    range and bearing noise 0.1 m and 0.05 rad. Motion noise: alpha_scale x the sheet 09 alpha.
    """
    alpha = tuple(float(alpha_scale * a) for a in ALPHA_SHEET09)
    run = simulator.simulate(simulator.SimConfig(n_landmarks=n_landmarks, alpha=alpha), seed)
    return run.landmarks, run.poses, run.steps, run.config.alpha, run.config.meas_cov


# ---------------------------------------------------------------- the filter loop (fastslam.py:194-206)
def estimate(p: Particles) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted mean pose (circular mean of the heading), and for each landmark the weighted mean and the covariance
    of the mixture of the particle EKFs: sum_k w_k (Sigma_k + d_k d_k^T), d_k = mu_k - mean (NaN if unseen).
    The same moments as FastSLAM1.estimate (fundamentals/landmark_slam/fastslam.py:168)."""
    w = normalized_weights(p.logw)
    pose, _ = fastslam.particle_pose_moments(p.poses, w)
    M = p.mu.shape[1]
    lm, lm_cov = np.full((M, 2), np.nan), np.full((M, 2, 2), np.nan)
    if p.seen.any():
        mu = p.mu[:, p.seen]
        lm[p.seen] = np.einsum("k,kji->ji", w, mu)
        d = mu - lm[p.seen]
        lm_cov[p.seen] = np.einsum("k,kjab->jab", w, p.sigma[:, p.seen]) + np.einsum("k,kja,kjb->jab", w, d, d)
    return pose, lm, lm_cov


def effective_sample_size(logw) -> float:
    """n_eff = 1 / sum w_k^2 (deck 15 p34): N for equal weights, 1 if one particle has all the weight."""
    w = normalized_weights(logw)
    return float(1.0 / np.sum(w * w))


def run_fastslam(m, steps, n_landmarks: int, n_particles: int = 100, alpha=ALPHA_SHEET09, meas_cov=MEAS_COV_SHEET09,
                 seed: int = 0, start=(0.0, 0.0, 0.0)) -> dict:
    """Run FastSLAM 1.0 with the three task functions of module m: sample, update the maps and weights, resample.

    Order of one step as in the framework (fastslam.py:194-206): sample_motion_model, eval_sensor_model,
    estimate (ours), resample_particles. One generator for all draws, seeded.
    Returns the estimated poses (T+1, 3), the landmark estimate (means and mixture covariances) of the last step,
    the map of the particle with the largest weight at the last step, the mean n_eff before resampling, the time.
    """
    rng = np.random.default_rng(seed)
    p = new_particles(n_particles, n_landmarks, start)
    poses = [np.asarray(start, dtype=float)]
    t0 = time.perf_counter()
    lm, lm_cov = np.full((n_landmarks, 2), np.nan), np.full((n_landmarks, 2, 2), np.nan)
    best, neff = None, []
    for s in steps:
        p.poses = m.sample_motion_model(p.poses, s.odometry, alpha, rng)
        m.eval_sensor_model(p, s.ids, s.z, meas_cov)
        pose, lm, lm_cov = estimate(p)
        poses.append(pose)
        neff.append(effective_sample_size(p.logw))
        k = int(np.argmax(p.logw))
        best = (p.mu[k].copy(), p.sigma[k].copy(), p.seen.copy())    # the map of the best particle, before resampling
        p = m.resample_particles(p, rng)
    return {"poses": np.array(poses), "landmarks": lm, "landmark_cov": lm_cov, "particles": p, "best_map": best,
            "neff_mean": float(np.mean(neff)) if neff else float(n_particles),
            "ms_per_step": 1e3 * (time.perf_counter() - t0) / max(1, len(steps))}


ate = metrics.ate
landmark_rmse = metrics.landmark_rmse
mean_std = metrics.mean_std


# ---------------------------------------------------------------- plots
def plot_runs(path, panels: list) -> None:
    """One panel per run. Each panel: dict with title, landmarks (true), est_poses, particles, est_landmarks,
    est_landmark_cov (the weighted estimate of the last step) and optional true_poses."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fundamentals.landmark_slam.demo import ellipse
    from fundamentals.landmark_slam.plots import BLUE, ORANGE, TEXT, TEXT2

    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 5.0), squeeze=False)
    for ax, d in zip(axes[0], panels):
        p = d["particles"]
        mu, sigma = d["est_landmarks"], d["est_landmark_cov"]
        seen = np.all(np.isfinite(mu), axis=1)
        if d.get("true_poses") is not None:
            ax.plot(d["true_poses"][:, 0], d["true_poses"][:, 1], color=TEXT2, lw=1.2, ls=":", label="true path")
        ax.plot(d["est_poses"][:, 0], d["est_poses"][:, 1], color=BLUE, lw=1.5, label="weighted mean pose")
        ax.plot(p.poses[:, 0], p.poses[:, 1], ".", color=ORANGE, ms=3, label="particles, last step")
        ax.plot(d["landmarks"][:, 0], d["landmarks"][:, 1], "+", color=TEXT, ms=10, mew=1.5, label="true landmarks")
        for j in np.flatnonzero(seen):
            ax.add_patch(ellipse(mu[j], sigma[j], ORANGE))
        ax.plot([], [], color=ORANGE, lw=1.2, label="landmark estimate, 95 % ellipse (all particles)")
        ax.set_aspect("equal")
        ax.set_xlim(-1.5, 11.5)
        ax.set_ylim(-1.5, 11.0)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(d["title"], fontsize=8)
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
