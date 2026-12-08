"""Error and consistency measures. Both filters return one `Estimate` per step.

NEES protocol of this repository (pora_solutions/_notes/_review/ch14-ekf-slam/nees_1000_runs.py):
- NEES = e^T P^-1 e with e = truth - estimate (line 32). An exact filter gives the mean `dof`.
- The 95 % band of the mean over R runs is chi2.ppf([0.025, 0.975], dof * R) / R (line 36).
- The share of runs above chi2.ppf(0.95, dof) is 5 % for an exact filter (line 40).
Pose NEES reuses `compute_nees` of isaac-sim/lime_lab/sensor_fusion.py (via `_repo`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from ._repo import absolute_trajectory_rmse, compute_nees, wrap_angle


@dataclass
class Estimate:
    """What a filter believes after one step. Landmarks in id order; rows of unseen landmarks are NaN."""

    pose: np.ndarray  # (3,)
    pose_cov: np.ndarray  # (3, 3)
    landmarks: np.ndarray  # (M, 2)
    landmark_cov: np.ndarray  # (M, 2, 2)
    full_cov: np.ndarray | None = None  # (3 + 2 M_seen, 3 + 2 M_seen), seen landmarks in id order
    extra: dict = field(default_factory=dict)


def nees_band(dof: int, runs: int, level: float = 0.95) -> tuple[float, float]:
    """Band of the mean NEES of `runs` independent runs of an exact filter (nees_1000_runs.py:36)."""
    a = (1.0 - level) / 2.0
    lo, hi = stats.chi2.ppf([a, 1.0 - a], dof * runs) / runs
    return float(lo), float(hi)


def share_above(nees: np.ndarray, dof: int, level: float = 0.95) -> float:
    """Share of values above the `level` point of chi2(dof) (nees_1000_runs.py:40). 0.05 for an exact filter."""
    nees = np.asarray(nees, dtype=float)
    nees = nees[np.isfinite(nees)]
    return float(np.mean(nees > stats.chi2.ppf(level, dof))) if nees.size else float("nan")


def pose_nees(true_poses: np.ndarray, estimates: list[Estimate]) -> np.ndarray:
    """Pose NEES (3 DoF) per step. NaN where the pose covariance is singular (for example 1 particle)."""
    means = np.array([e.pose for e in estimates])
    covs = np.array([e.pose_cov for e in estimates])
    out = compute_nees(np.asarray(true_poses), means, covs)
    singular = np.array([np.linalg.cond(c) > 1e12 for c in covs])
    out[singular] = np.nan
    return out


def landmark_nees(true_landmarks: np.ndarray, est: Estimate) -> np.ndarray:
    """NEES (2 DoF) of each seen landmark at one step. NaN for unseen landmarks."""
    out = np.full(len(true_landmarks), np.nan)
    for j, (m, P) in enumerate(zip(est.landmarks, est.landmark_cov)):
        if np.all(np.isfinite(m)) and np.linalg.cond(P) < 1e12:
            e = true_landmarks[j] - m
            out[j] = float(e @ np.linalg.solve(P, e))
    return out


def full_nees(true_pose: np.ndarray, true_landmarks: np.ndarray, est: Estimate) -> tuple[float, int]:
    """NEES of the joint state (pose and all seen landmarks) and its degrees of freedom."""
    seen = np.all(np.isfinite(est.landmarks), axis=1)
    e_pose = true_pose - est.pose
    e_pose[2] = wrap_angle(e_pose[2])
    e = np.concatenate([e_pose, (true_landmarks[seen] - est.landmarks[seen]).ravel()])
    if est.full_cov is None or np.linalg.cond(est.full_cov) > 1e14:
        return float("nan"), e.size
    return float(e @ np.linalg.solve(est.full_cov, e)), e.size


def ate(true_poses: np.ndarray, est_poses: np.ndarray) -> float:
    """Position RMSE over the trajectory. Reuses slam_utils.absolute_trajectory_rmse.

    That function aligns the first positions. Both filters start at the true start pose,
    so the alignment changes nothing here.
    """
    return absolute_trajectory_rmse(np.asarray(true_poses), np.asarray(est_poses))


def landmark_rmse(true_landmarks: np.ndarray, est_landmarks: np.ndarray) -> float:
    """RMS distance between true and estimated position over the seen landmarks."""
    seen = np.all(np.isfinite(est_landmarks), axis=1)
    if not np.any(seen):
        return float("nan")
    d = np.linalg.norm(true_landmarks[seen] - est_landmarks[seen], axis=1)
    return float(np.sqrt(np.mean(d**2)))


def mean_std(values) -> dict:
    """Mean, standard deviation, median and count of the finite values."""
    v = np.asarray(values, dtype=float)
    f = v[np.isfinite(v)]
    if f.size == 0:
        return {"mean": None, "std": None, "median": None, "n": 0, "n_nonfinite": int(v.size)}
    return {
        "mean": float(f.mean()),
        "std": float(f.std(ddof=1)) if f.size > 1 else 0.0,
        "median": float(np.median(f)),
        "n": int(f.size),
        "n_nonfinite": int(v.size - f.size),
    }
