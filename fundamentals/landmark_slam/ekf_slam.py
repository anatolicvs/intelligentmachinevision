"""EKF-SLAM for the odometry and range-bearing models of sheet 09 (the baseline for FastSLAM).

Why not reuse the repository EKF-SLAMs:
- third_party/pora-exercises/ch14/exercises/ekf_slam.ipynb: velocity model, a fixed count of 4 landmarks in the state from t = 0,
  and the landmarks are measured in the robot frame (not range-bearing).
- isaac-sim/lime_lab/sensor_fusion.py `LimeEKFSLAM`: velocity model (v, w, dt); a new landmark gets the fixed
  covariance 0.5 I and zero cross-covariance (method `update`). Lecture 13 p27 needs G_R and G_z there.
This class follows lecture 13: prediction p22, update p26, new landmarks p27.

Ours: the cost per step touches only the state of the landmarks seen so far (3 + 2 n_map numbers).
Prediction is O(n) (only the robot rows change), each update is O(n^2) (lecture 13 p47).
"""

from __future__ import annotations

import numpy as np

from ._repo import wrap_angle
from .metrics import Estimate
from .models import (
    ALPHA_SHEET09,
    MEAS_COV_SHEET09,
    innovation,
    inv2,
    inverse_observe,
    inverse_observe_jacobians,
    motion,
    motion_jacobians,
    observe,
    observe_jacobian_landmark,
    observe_jacobian_pose,
    odometry_cov,
)


class EKFSLAM:
    """EKF-SLAM with known correspondences. State: [x, y, theta, m_1x, m_1y, ...] in order of first sight."""

    def __init__(self, n_landmarks: int, alpha=ALPHA_SHEET09, meas_cov=MEAS_COV_SHEET09, init_pose=(0.0, 0.0, 0.0)):
        self.M = int(n_landmarks)
        self.alpha = tuple(alpha)
        self.R = np.asarray(meas_cov, dtype=float)
        self.mu = np.zeros(3 + 2 * self.M)
        self.mu[:3] = init_pose
        self.P = np.zeros((3 + 2 * self.M, 3 + 2 * self.M))  # the start pose is certain, as in the course
        self.slot_of_id = np.full(self.M, -1)
        self.id_of_slot = np.full(self.M, -1)
        self.n_map = 0
        self.nis: list[float] = []  # normalized innovation squared of each update (2 DoF)

    @property
    def n(self) -> int:
        return 3 + 2 * self.n_map

    def step(self, u: np.ndarray, ids: np.ndarray, z: np.ndarray, full: bool = False) -> Estimate:
        self.predict(u)
        self.update(ids, z)
        return self.estimate(full)

    def predict(self, u: np.ndarray) -> None:
        """Lecture 13 p22: Sigma_R <- F_x Sigma_R F_x^T + F_u U F_u^T; Sigma_RM <- F_x Sigma_RM."""
        n = self.n
        G, V = motion_jacobians(self.mu[:3], u)
        self.mu[:3] = motion(self.mu[:3], u)
        P = self.P
        P[:3, :3] = G @ P[:3, :3] @ G.T + V @ odometry_cov(u, self.alpha) @ V.T
        P[:3, 3:n] = G @ P[:3, 3:n]
        P[3:n, :3] = P[:3, 3:n].T

    def update(self, ids: np.ndarray, z: np.ndarray) -> None:
        for j, zi in zip(np.asarray(ids, dtype=int), np.asarray(z, dtype=float).reshape(-1, 2)):
            s = self.slot_of_id[j]
            if s < 0:
                self._add_landmark(int(j), zi)
            else:
                self._correct(int(s), zi)

    def estimate(self, full: bool = False) -> Estimate:
        lm = np.full((self.M, 2), np.nan)
        lm_cov = np.full((self.M, 2, 2), np.nan)
        n_map = self.n_map
        ids = self.id_of_slot[:n_map]
        if n_map:
            lm[ids] = self.mu[3 : self.n].reshape(-1, 2)
            for s, j in enumerate(ids):
                i = 3 + 2 * s
                lm_cov[j] = self.P[i : i + 2, i : i + 2]
        full_cov = None
        if full:
            order = np.argsort(ids)  # seen landmarks in id order, as in metrics.full_nees
            idx = np.concatenate([np.arange(3)] + [[3 + 2 * s, 4 + 2 * s] for s in order]).astype(int)
            full_cov = self.P[np.ix_(idx, idx)].copy()
        return Estimate(self.mu[:3].copy(), self.P[:3, :3].copy(), lm, lm_cov, full_cov)

    # ----- internals -----

    def _add_landmark(self, j: int, z: np.ndarray) -> None:
        """Lecture 13 p27: m = g(x_R, z); Sigma_M = G_R Sigma_R G_R^T + G_z R G_z^T; Sigma_{M,X} = G_R Sigma_{R,X}."""
        s, n = self.n_map, self.n
        self.slot_of_id[j], self.id_of_slot[s] = s, j
        pose = self.mu[:3]
        G_R, G_z = inverse_observe_jacobians(pose, z)
        P = self.P
        self.mu[n : n + 2] = inverse_observe(pose, z)
        cross = G_R @ P[:3, :n]  # covariance of the new landmark with the old state
        P[n : n + 2, :n] = cross
        P[:n, n : n + 2] = cross.T
        P[n : n + 2, n : n + 2] = G_R @ P[:3, :3] @ G_R.T + G_z @ self.R @ G_z.T
        self.n_map += 1

    def _correct(self, s: int, z: np.ndarray) -> None:
        """Lecture 13 p26: the usual Kalman filter update, with a sparse H (pose and one landmark)."""
        n = self.n
        i = 3 + 2 * s
        cols = np.array([0, 1, 2, i, i + 1])
        pose, m = self.mu[:3], self.mu[i : i + 2]
        Hs = np.hstack([observe_jacobian_pose(pose, m), observe_jacobian_landmark(pose, m)])  # 2 x 5
        P = self.P
        PHt = P[:n, cols] @ Hs.T  # n x 2
        S = Hs @ PHt[cols] + self.R
        Si = inv2(S)
        nu = innovation(z, observe(pose, m))
        K = PHt @ Si
        self.mu[:n] += K @ nu
        self.mu[2] = wrap_angle(self.mu[2])
        P[:n, :n] -= K @ PHt.T  # P - K S K^T, O(n^2)
        P[:n, :n] = 0.5 * (P[:n, :n] + P[:n, :n].T)
        self.nis.append(float(nu @ Si @ nu))


class EKFSLAMNN(EKFSLAM):
    """EKF-SLAM with unknown correspondences: nearest neighbour in Mahalanobis distance with two gates.

    Lecture 13 p25 names the data association step. The rule is ours and equals FastSLAM1ML's rule:
    d2 <= gate_match: update; d2 > gate_new: new landmark; in between: ignore the reading.
    `true_ids` serves only to count wrong associations.
    """

    def __init__(self, capacity: int, gate_match: float = 10.6, gate_new: float = 18.4, **kw):
        super().__init__(capacity, **kw)
        self.gate_match, self.gate_new = float(gate_match), float(gate_new)
        self.creator: list[int] = []
        self.n_match = 0
        self.n_wrong = 0

    def step(self, u, ids, z, full: bool = False) -> Estimate:
        self.predict(u)
        for zi, t in zip(np.asarray(z, dtype=float).reshape(-1, 2), np.asarray(ids)):
            self._associate_one(zi, int(t))
        return self.estimate(full=False)

    def _associate_one(self, z: np.ndarray, true_id: int) -> None:
        n_map = self.n_map
        d2 = np.inf
        if n_map:
            pose = self.mu[:3]
            m = self.mu[3 : self.n].reshape(-1, 2)
            Hp = observe_jacobian_pose(pose[None, :], m)  # (n_map, 2, 3)
            Hl = observe_jacobian_landmark(pose[None, :], m)  # (n_map, 2, 2)
            P = self.P
            Prr = P[:3, :3]
            Prm = np.stack([P[:3, 3 + 2 * s : 5 + 2 * s] for s in range(n_map)])  # (n_map, 3, 2)
            Pmm = np.stack([P[3 + 2 * s : 5 + 2 * s, 3 + 2 * s : 5 + 2 * s] for s in range(n_map)])
            S = (
                Hp @ Prr @ np.swapaxes(Hp, 1, 2)
                + Hp @ Prm @ np.swapaxes(Hl, 1, 2)
                + Hl @ np.swapaxes(Prm, 1, 2) @ np.swapaxes(Hp, 1, 2)
                + Hl @ Pmm @ np.swapaxes(Hl, 1, 2)
                + self.R
            )
            nu = innovation(z, observe(pose[None, :], m))
            maha = np.einsum("ka,kab,kb->k", nu, inv2(S), nu)
            best = int(np.argmin(maha))
            d2 = float(maha[best])
        if d2 <= self.gate_match:
            self._correct(best, z)
            self.n_match += 1
            self.n_wrong += int(self.creator[best] != true_id)
        elif d2 > self.gate_new and n_map < self.M:
            self._add_landmark(n_map, z)  # slot = id: the filter does not know the true id
            self.creator.append(true_id)

    def map(self) -> tuple[np.ndarray, np.ndarray]:
        return self.mu[3 : self.n].reshape(-1, 2).copy(), np.array(self.creator)


# ----- noise identification without ground truth (ours) -----


def innovation_report(steps, n_landmarks: int, alpha=ALPHA_SHEET09, meas_cov=MEAS_COV_SHEET09) -> dict:
    """Run EKF-SLAM over `steps` and collect the innovation statistics of all updates (not first sightings).

    Returns the mean NIS (2 for a consistent filter), the innovation log likelihood
    sum log N(nu; 0, S) (the data likelihood of the noise parameters), the mean of nu nu^T,
    the mean of H P H^T (the part of S that comes from the state), and the final filter.
    """
    ekf = EKFSLAM(n_landmarks, alpha=alpha, meas_cov=meas_cov)
    nu_sq, hph, loglik = [], [], 0.0
    for s in steps:
        ekf.predict(s.odometry)
        for j, z in zip(s.ids, s.z):
            slot = ekf.slot_of_id[j]
            if slot >= 0:
                i = 3 + 2 * slot
                cols = [0, 1, 2, i, i + 1]
                pose, m = ekf.mu[:3], ekf.mu[i : i + 2]
                H = np.hstack([observe_jacobian_pose(pose, m), observe_jacobian_landmark(pose, m)])
                HPH = H @ ekf.P[np.ix_(cols, cols)] @ H.T
                nu = innovation(z, observe(pose, m))
                Si = inv2(HPH + ekf.R)
                loglik += float(-0.5 * nu @ Si @ nu - np.log(2 * np.pi) - 0.5 * np.log(np.linalg.det(HPH + ekf.R)))
                nu_sq.append(nu * nu)
                hph.append(np.diag(HPH))
            ekf.update([j], [z])
    return {
        "mean_nis": float(np.mean(ekf.nis)),
        "loglik": loglik,
        "mean_nu_sq": np.mean(nu_sq, axis=0),
        "mean_hph_diag": np.mean(hph, axis=0),
        "n_updates": len(nu_sq),
        "filter": ekf,
    }


def fit_meas_cov(steps, n_landmarks: int, alpha=ALPHA_SHEET09, start=(0.01, 0.0025), iterations: int = 15) -> np.ndarray:
    """Covariance matching: R <- mean(nu nu^T) - mean(H P H^T), repeated until it settles (diagonal R).

    E[nu nu^T] = H P H^T + R holds for a consistent filter. Ours; a standard adaptive-filter idea.
    """
    R = np.diag(start)
    for _ in range(iterations):
        rep = innovation_report(steps, n_landmarks, alpha, R)
        R = np.diag(np.maximum(rep["mean_nu_sq"] - rep["mean_hph_diag"], 1e-8))
    return R
