"""Sheet 07, EKF: code that is not a task (ours). Constants, data, the filter loop, the simulator, metrics, plots.

exercise.py and solution.py load this module with course.sibling(__file__, "helpers").

Reused from the repository (import, no copy):
  load_course                  fundamentals/landmark_slam/course_data.py:105 (Python 3 port of the course reader)
  motion, motion_jacobians,    fundamentals/landmark_slam/models.py:42, :62, :29, :71, :94
  odometry_std, observe,
  observe_jacobian_pose
  wrap_angle                   third_party/pora-exercises/ch14/slam_utils.py:9 (through fundamentals/landmark_slam/models.py)
  simulate, SimConfig          fundamentals/landmark_slam/simulator.py:123, :47 (worlds with ground truth)
  compute_nees, nees_band,     fundamentals/landmark_slam/metrics.py (compute_nees: isaac-sim/lime_lab/sensor_fusion.py)
  ate, mean_std
  ellipse (95 %)               fundamentals/landmark_slam/demo.py:33
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
from scipy import stats

_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from fundamentals.landmark_slam import course_data, metrics, models, simulator  # noqa: E402
from mobile_robotics import course  # noqa: E402

# ---------------------------------------------------------------- constants of the sheet (sheet07.pdf p2)
#: Ex 2 (b): motion noise Q_t of the sheet, added in state space at every step (variances, [m^2, m^2, rad^2]).
MOTION_COV_SHEET07 = np.diag([0.2, 0.2, 0.02])
#: Ex 3 (b): measurement noise R_t of the sheet: 0.5 I, one variance [m^2] per range reading.
RANGE_VAR_SHEET07 = 0.5
#: Start belief of the course framework (kf_framework/code/kalman_filter.py:127-130).
MU0 = np.zeros(3)
SIGMA0 = np.eye(3)
#: 95 % point of chi2 with 3 degrees of freedom: an exact filter has pose NEES above it in 5 % of the steps.
CHI2_3_95 = float(stats.chi2.ppf(0.95, 3))

motion = models.motion                # g(x, u) of the odometry model, deck 06 p11 and p24 (heading wrapped)
wrap_angle = models.wrap_angle        # to [-pi, pi)
Step = course_data.Step               # one time step: odometry (3,), ids (k,), z (k, 2) = (range, bearing)


# ---------------------------------------------------------------- course data (private copy)
def course_data_dir() -> pathlib.Path:
    """Folder of world.dat and sensor_data.dat of the EKF framework (private, git-ignored)."""
    return course.data_file("kf_framework", "world.dat").parent


def have_course_data() -> bool:
    return course_data.course_data_available(course_data_dir())


def load_course_data() -> tuple[np.ndarray, list]:
    """Landmarks (M, 2) in id order and the steps, with 0-based ids. The readers of
    kf_framework and fastSLAM_framework are the same program (diff: one final newline)."""
    return course_data.load_course(course_data_dir())


# ---------------------------------------------------------------- checks
def numerical_jacobian(f, x, eps: float = 1e-6) -> np.ndarray:
    """Central differences: column j = (f(x + eps e_j) - f(x - eps e_j)) / (2 eps). The error is O(eps^2)."""
    x = np.asarray(x, dtype=float)
    f0 = np.atleast_1d(np.asarray(f(x), dtype=float))
    J = np.empty((f0.size, x.size))
    for j in range(x.size):
        d = np.zeros_like(x)
        d[j] = eps
        J[:, j] = (np.atleast_1d(f(x + d)) - np.atleast_1d(f(x - d))) / (2.0 * eps)
    return J


def matched_motion_cov(mu: np.ndarray, u: np.ndarray, alpha) -> np.ndarray:
    """Motion noise in state space for odometry noise of standard deviations odometry_std(u, alpha).

    Ours, after deck 11 p21 lines 3-6: V = dg/du maps the noise of the controls into the state space, Q = V M V^T.
    The deck shows it for the velocity model. Here it is the odometry model, with the std form of deck 06 p24.
    """
    _, V = models.motion_jacobians(np.asarray(mu, dtype=float), np.asarray(u, dtype=float))
    M = np.diag(models.odometry_std(u, alpha) ** 2)
    return V @ M @ V.T


# ---------------------------------------------------------------- the filter loop (kalman_filter.py:135-144)
def run_filter(prediction_step, correction_step, steps, landmarks, mu0=MU0, sigma0=SIGMA0,
               motion_cov=MOTION_COV_SHEET07, range_var=RANGE_VAR_SHEET07) -> dict:
    """Run one EKF over all steps: predict with the odometry, then correct with the ranges of that step.

    prediction_step, correction_step: the two task functions (of exercise.py or solution.py).
    motion_cov: a 3x3 array, or a function f(mu, u) that returns one (for the matched noise of the study).
    Returns means (T+1, 3), covs (T+1, 3, 3) and the innovation statistics of each step with readings:
    NIS = nu^T S^-1 nu with S = H Sigma_bar H^T + R, and its degrees of freedom (the number of readings).
    The statistics use the reference model of fundamentals/landmark_slam/models.py, not the tasks.
    """
    landmarks = np.asarray(landmarks, dtype=float)
    mu, sigma = np.asarray(mu0, dtype=float).copy(), np.asarray(sigma0, dtype=float).copy()
    means, covs, nis, dof, loglik = [mu.copy()], [sigma.copy()], [], [], []
    for s in steps:
        Q = motion_cov(mu, s.odometry) if callable(motion_cov) else motion_cov
        mu, sigma = prediction_step(mu, sigma, s.odometry, Q)
        if len(s.ids):
            lm = landmarks[s.ids]
            z_hat = models.observe(mu, lm)[:, 0]
            H = models.observe_jacobian_pose(mu, lm)[:, 0, :]
            S = H @ sigma @ H.T + range_var * np.eye(len(s.ids))
            nu = s.z[:, 0] - z_hat
            q = float(nu @ np.linalg.solve(S, nu))
            nis.append(q)
            dof.append(len(s.ids))
            loglik.append(-0.5 * (q + np.linalg.slogdet(2.0 * np.pi * S)[1]))
        mu, sigma = correction_step(mu, sigma, s.ids, s.z[:, 0], landmarks, range_var)
        means.append(np.asarray(mu, dtype=float).copy())
        covs.append(np.asarray(sigma, dtype=float).copy())
    return {"means": np.array(means), "covs": np.array(covs), "nis": np.array(nis), "dof": np.array(dof),
            "loglik": float(np.sum(loglik))}


def dead_reckoning(steps, mu0=MU0) -> np.ndarray:
    """Poses from the odometry alone (no correction). Shape (T+1, 3)."""
    poses = [np.asarray(mu0, dtype=float)]
    for s in steps:
        poses.append(motion(poses[-1], s.odometry))
    return np.array(poses)


# ---------------------------------------------------------------- simulated data with ground truth
def simulate(seed: int, n_landmarks: int = 9, alpha=models.ALPHA_SHEET09, range_std: float = 0.1,
             bearing_std: float = 0.05):
    """A course-like run with true poses (fundamentals/landmark_slam/simulator.py). The filter uses only the ranges.

    Defaults: 9 random landmarks in [0, 10]^2, the course-like waypoint path (about 32 m, steps of 0.1 m),
    odometry noise alpha = (0.1, 0.1, 0.05, 0.05) (the sheet 09 values), range std 0.1 m, readings below 5 m.
    """
    cfg = simulator.SimConfig(n_landmarks=n_landmarks, alpha=tuple(alpha),
                              meas_cov=np.diag([range_std ** 2, bearing_std ** 2]))
    run = simulator.simulate(cfg, seed)
    return run.landmarks, run.poses, run.steps


def errors(true_poses: np.ndarray, means: np.ndarray, covs: np.ndarray | None = None) -> dict:
    """Trajectory error (ATE), final position error, heading RMSE and, with covs, the pose NEES of each step."""
    out = {
        "ate": metrics.ate(true_poses, means),
        "final_pos_err": float(np.hypot(*(true_poses[-1, :2] - means[-1, :2]))),
        "heading_rmse": float(np.sqrt(np.mean(wrap_angle(true_poses[:, 2] - means[:, 2]) ** 2))),
    }
    if covs is not None:
        out["nees"] = metrics.compute_nees(true_poses, means, covs)
    return out


nees_band = metrics.nees_band
mean_std = metrics.mean_std


# ---------------------------------------------------------------- plots
def plot_course_runs(path, landmarks, runs, odometry_path, every: int = 15) -> None:
    """One panel per run: EKF path with 95 % position ellipses every `every` steps, odometry path, landmarks.

    runs: list of (title, output of run_filter).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fundamentals.landmark_slam.demo import ellipse
    from fundamentals.landmark_slam.plots import BLUE, ORANGE, TEXT, TEXT2

    fig, axes = plt.subplots(1, len(runs), figsize=(5.4 * len(runs), 5.0), squeeze=False)
    for ax, (title, out) in zip(axes[0], runs):
        means, covs = out["means"], out["covs"]
        ax.plot(odometry_path[:, 0], odometry_path[:, 1], color=TEXT2, lw=1.2, ls=":", label="odometry only")
        ax.plot(means[:, 0], means[:, 1], color=BLUE, lw=1.6, label="EKF mean")
        for k in range(0, len(means), every):
            ax.add_patch(ellipse(means[k, :2], covs[k, :2, :2], ORANGE))
        ax.plot([], [], color=ORANGE, lw=1.2, label=f"95 % position ellipse, every {every} steps")
        ax.plot(landmarks[:, 0], landmarks[:, 1], "+", color=TEXT, ms=10, mew=1.5, label="landmarks (known)")
        ax.set_aspect("equal")
        ax.set_xlim(-3.0, 12.0)
        ax.set_ylim(-3.0, 11.0)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(title, fontsize=8)
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_study(path, curves: dict, band: tuple[float, float], ate: dict, title: str = "") -> None:
    """Left: mean pose NEES over the runs at each step (log scale) with the 95 % band of an exact filter.
    Right: mean position error over the runs at each step. curves: label -> (mean NEES (T+1,), mean error (T+1,))."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fundamentals.landmark_slam.plots import AQUA, BLUE, ORANGE, TEXT2

    colors = [BLUE, ORANGE, AQUA]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for (label, (nees, err)), c in zip(curves.items(), colors):
        if nees is not None:
            axes[0].plot(np.arange(len(nees)), nees, color=c, lw=1.5, label=label)
        axes[1].plot(np.arange(len(err)), err, color=c, lw=1.5, label=f"{label} (ATE {ate[label]:.3f} m)")
    axes[0].axhspan(band[0], band[1], color=TEXT2, alpha=0.2, label="95 % band of an exact filter")
    axes[0].axhline(3.0, color=TEXT2, lw=0.8)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("mean pose NEES over the runs")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("mean position error [m]")
    axes[1].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
