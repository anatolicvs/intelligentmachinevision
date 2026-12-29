"""FastSLAM 1.0: particles for the robot path, one small EKF per landmark in each particle.

Algorithm: fastSLAM_algorithm.pdf p2-p4 (`FastSLAM1.0_known_correspondence`), lecture 14 p20-p24.
Sheet 09 tasks: (a) `sample_motion` in models.py, (b) `FastSLAM1._update_one`, (c) `low_variance_resample`.
Course framework that these replace: fastSLAM_framework/code/fastslam.py:52-177 (Python 2, one dict per particle).

Ours, not in the course:
- All N particles are NumPy arrays. One landmark update runs for all particles at once.
- Weights are kept as logarithms. A product of many small likelihoods does not underflow.
- Resampling policy: "always" (the course, fastslam.py:206), "neff" (resample when n_eff < threshold * N,
  lecture 15 p34-35) or "never".
- The genealogy (parent index per step) gives the path of each final particle and the path degeneracy.
- `FastSLAM1ML`: unknown correspondences, maximum likelihood per particle (lecture 14 p31-32).
"""

from __future__ import annotations

import numpy as np

from ._repo import wrap_angle
from .metrics import Estimate
from .models import (
    ALPHA_SHEET09,
    MEAS_COV_SHEET09,
    gaussian_loglik2,
    innovation,
    inv2,
    inverse_observe,
    observe,
    observe_jacobian_landmark,
    sample_motion,
)


def low_variance_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Stochastic universal sampling (lecture 09 p25; sheet09sol p5). Returns parent indices, shape (N,).

    One random number u_1 in (0, 1/N]; the pointers are u_j = u_1 + (j - 1)/N.
    Particle i gets each pointer that falls in (c_{i-1}, c_i], c = cumulative weights.
    """
    w = np.asarray(weights, dtype=float)
    n = w.size
    c = np.cumsum(w / w.sum())
    c[-1] = 1.0  # guard against round-off: the last pointer must find a particle
    u = (1.0 - rng.random()) / n + np.arange(n) / n  # 1 - U[0, 1) lies in (0, 1]
    return np.searchsorted(c, u, side="left")


def multinomial_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """N independent draws, like `np.random.choice` in third_party/pora-exercises/ch13 (for comparison only)."""
    w = np.asarray(weights, dtype=float)
    return rng.choice(w.size, size=w.size, p=w / w.sum())


def effective_sample_size(weights: np.ndarray) -> float:
    """n_eff = 1 / sum(w_i^2) for normalized weights (lecture 15 p34)."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return float(1.0 / np.sum(w * w))


def _normalized(logw: np.ndarray) -> np.ndarray:
    w = np.exp(logw - logw.max())
    return w / w.sum()


def particle_pose_moments(poses: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean (circular for the heading) and weighted covariance of particle poses."""
    mean = np.empty(3)
    mean[:2] = w @ poses[:, :2]
    mean[2] = np.arctan2(w @ np.sin(poses[:, 2]), w @ np.cos(poses[:, 2]))
    d = poses - mean
    d[:, 2] = wrap_angle(d[:, 2])
    return mean, np.einsum("k,ki,kj->ij", w, d, d)


class FastSLAM1:
    """FastSLAM 1.0 with known correspondences.

    Landmarks get a slot in the order of their first observation, as in EKF-SLAM (lecture 13 p27).
    Each step touches only the first `n_map` slots, so the cost grows with the map, not with the world.
    """

    def __init__(
        self,
        n_particles: int,
        n_landmarks: int,
        alpha=ALPHA_SHEET09,
        meas_cov: np.ndarray = MEAS_COV_SHEET09,
        resample: str = "always",
        neff_threshold: float = 0.5,
        init_pose=(0.0, 0.0, 0.0),
        rng: np.random.Generator | int | None = None,
        resampler=low_variance_resample,
        keep_history: bool = True,
    ):
        if resample not in ("always", "neff", "never"):
            raise ValueError(resample)
        self.N, self.M = int(n_particles), int(n_landmarks)
        self.alpha = tuple(alpha)
        self.R = np.asarray(meas_cov, dtype=float)
        self.policy, self.neff_threshold = resample, float(neff_threshold)
        self.rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.resampler = resampler
        # Algorithm line 3: particle k = <x^k, <mu_1^k, Sigma_1^k>, ...>. The start pose is certain, as in the course.
        self.poses = np.tile(np.asarray(init_pose, dtype=float), (self.N, 1))
        self.mu = np.zeros((self.N, self.M, 2))
        self.sigma = np.zeros((self.N, self.M, 2, 2))
        self.slot_of_id = np.full(self.M, -1)
        self.id_of_slot = np.full(self.M, -1)
        self.n_map = 0
        self.logw = np.zeros(self.N)
        self.keep_history = keep_history
        self.pose_history = [self.poses.copy()]  # poses before resampling, one (N, 3) array per step
        self.parents: list[np.ndarray] = []  # parent index of each particle after the step
        self.root = np.arange(self.N)  # ancestor at t = 0 of each current particle
        self.distinct_roots = [self.N]
        self.neff_history: list[float] = []
        self.n_resamples = 0

    # ----- public API -----

    @property
    def weights(self) -> np.ndarray:
        return _normalized(self.logw)

    def step(self, u: np.ndarray, ids: np.ndarray, z: np.ndarray, full: bool = False) -> Estimate:
        """One filter cycle: sample poses, update maps and weights, estimate, resample (fastslam.py:194-206)."""
        self.predict(u)
        self.update(ids, z)
        est = self.estimate(full)
        self.resample()
        return est

    def predict(self, u: np.ndarray) -> None:
        """Algorithm line 4: x_t^k ~ p(x_t | x_{t-1}^k, u_t), for all k at once."""
        self.poses = sample_motion(self.poses, u, self.alpha, self.rng)

    def update(self, ids: np.ndarray, z: np.ndarray) -> None:
        """Algorithm lines 5-18 for each reading of the step, in file order (as in the course)."""
        for j, zi in zip(np.asarray(ids, dtype=int), np.asarray(z, dtype=float).reshape(-1, 2)):
            self._update_one(int(j), zi)
        if self.keep_history:
            self.pose_history.append(self.poses.copy())
        self.neff_history.append(effective_sample_size(self.weights))

    def resample(self) -> bool:
        """Algorithm line 19 (25 in the long form). Returns True when the filter resampled."""
        do = self.policy == "always" or (
            self.policy == "neff" and self.neff_history and self.neff_history[-1] < self.neff_threshold * self.N
        )
        if do:
            idx = self.resampler(self.weights, self.rng)
            n = self.n_map
            self.poses = self.poses[idx]
            self.mu[:, :n] = self.mu[idx, :n]  # the naive O(N M) copy of lecture 14 p26
            self.sigma[:, :n] = self.sigma[idx, :n]
            self.logw = np.zeros(self.N)
            self.root = self.root[idx]
            self.n_resamples += 1
        else:
            idx = np.arange(self.N)
        if self.keep_history:
            self.parents.append(idx)
        self.distinct_roots.append(int(np.unique(self.root).size))
        return do

    def estimate(self, full: bool = False) -> Estimate:
        """Weighted moments of the particle set. Landmark covariance = mixture covariance."""
        w = self.weights
        mean, cov = particle_pose_moments(self.poses, w)
        lm = np.full((self.M, 2), np.nan)
        lm_cov = np.full((self.M, 2, 2), np.nan)
        n = self.n_map
        if n:
            mu = self.mu[:, :n]
            m_bar = np.einsum("k,kji->ji", w, mu)
            d = mu - m_bar
            c = np.einsum("k,kjab->jab", w, self.sigma[:, :n]) + np.einsum("k,kja,kjb->jab", w, d, d)
            ids = self.id_of_slot[:n]
            lm[ids], lm_cov[ids] = m_bar, c
        full_cov = self._full_cov(w, mean) if full else None
        return Estimate(mean, cov, lm, lm_cov, full_cov, {"n_eff": self.neff_history[-1] if self.neff_history else self.N})

    def best_index(self) -> int:
        return int(np.argmax(self.logw))

    def particle_path(self, k: int) -> np.ndarray:
        """Pose history of current particle k, recovered from the genealogy. Shape (T + 1, 3)."""
        if not self.keep_history:
            raise RuntimeError("keep_history=False")
        T = len(self.parents)
        path = np.empty((T + 1, 3))
        idx = k
        for t in range(T, 0, -1):
            idx = self.parents[t - 1][idx]  # index in the set before resampling at step t
            path[t] = self.pose_history[t][idx]
        path[0] = self.pose_history[0][idx]
        return path

    def ancestor_profile(self) -> np.ndarray:
        """Distinct ancestors of the current set among the particles of step s, for s = 0..T.

        Entry s counts the particles of step s (before resampling) that have a descendant now.
        Entry 0 counts the start particles. Path degeneracy: the entries for small s drop to 1.
        """
        T = len(self.parents)
        out = np.empty(T + 1, dtype=int)
        idx = np.arange(self.N)
        for t in range(T, 0, -1):
            idx = np.unique(self.parents[t - 1][idx])
            out[t] = idx.size
        out[0] = out[1] if T else self.N
        return out

    # ----- internals -----

    def _slot(self, j: int) -> tuple[int, bool]:
        s = self.slot_of_id[j]
        if s >= 0:
            return int(s), False
        s = self.n_map
        self.slot_of_id[j], self.id_of_slot[s] = s, j
        self.n_map += 1
        return s, True

    def _update_one(self, j: int, z: np.ndarray) -> None:
        s, new = self._slot(j)
        if new:
            # Lines 7-10: initialize mean and covariance from this one reading; weight factor p0 (same for all k).
            m = inverse_observe(self.poses, z)
            H = observe_jacobian_landmark(self.poses, m)
            Hi = inv2(H)
            self.mu[:, s] = m
            self.sigma[:, s] = Hi @ self.R @ np.swapaxes(Hi, -1, -2)
            return
        # Long form, lines 12-18 (fastSLAM_algorithm.pdf p4).
        m, P = self.mu[:, s], self.sigma[:, s]
        z_hat = observe(self.poses, m)  # line 12
        H = observe_jacobian_landmark(self.poses, m)  # line 13
        Ht = np.swapaxes(H, -1, -2)
        Q = H @ P @ Ht + self.R  # line 14
        K = P @ Ht @ inv2(Q)  # line 15
        nu = innovation(z, z_hat)
        self.mu[:, s] = m + np.einsum("kab,kb->ka", K, nu)  # line 16
        P_new = (np.eye(2) - K @ H) @ P  # line 17
        self.sigma[:, s] = 0.5 * (P_new + np.swapaxes(P_new, -1, -2))
        self.logw += gaussian_loglik2(nu, Q)  # line 18, as a logarithm

    def _full_cov(self, w: np.ndarray, mean: np.ndarray) -> np.ndarray:
        """Covariance of the joint state (pose, seen landmarks in id order) of the particle mixture."""
        order = np.argsort(self.id_of_slot[: self.n_map])
        mu = self.mu[:, : self.n_map][:, order].reshape(self.N, -1)
        sig = self.sigma[:, : self.n_map][:, order]
        d_pose = self.poses - mean
        d_pose[:, 2] = wrap_angle(d_pose[:, 2])
        d = np.concatenate([d_pose, mu - w @ mu], axis=1)
        C = np.einsum("k,ki,kj->ij", w, d, d)
        for a in range(self.n_map):
            i = 3 + 2 * a
            C[i : i + 2, i : i + 2] += np.einsum("k,kij->ij", w, sig[:, a])
        return C


class FastSLAM1ML(FastSLAM1):
    """FastSLAM 1.0 with unknown correspondences: maximum likelihood association per particle.

    Lecture 14 p32: pick the most probable landmark; if its probability is too low, make a new landmark.
    Our rule for "too low" uses the Mahalanobis distance d2 of the best landmark:
    d2 <= gate_match: update that landmark; d2 > gate_new: new landmark; in between: ignore the reading.
    A new or ignored reading multiplies the weight by p0 = N(d2 = gate_new; S = R) (our choice).
    `true_id` serves only to count wrong associations; the filter never reads it for its decisions.
    """

    def __init__(self, n_particles: int, capacity: int, gate_match: float = 10.6, gate_new: float = 18.4, **kw):
        super().__init__(n_particles, capacity, **kw)
        self.count = np.zeros(self.N, dtype=int)
        self.creator = np.full((self.N, self.M), -1)
        self.n_match = np.zeros(self.N)
        self.n_wrong = np.zeros(self.N)
        self.gate_match, self.gate_new = float(gate_match), float(gate_new)
        self.log_p0 = float(-0.5 * gate_new - np.log(2 * np.pi) - 0.5 * np.log(np.linalg.det(self.R)))

    def update(self, ids: np.ndarray, z: np.ndarray, true_ids: np.ndarray | None = None) -> None:
        z = np.asarray(z, dtype=float).reshape(-1, 2)
        true_ids = np.full(len(z), -1) if true_ids is None else np.asarray(true_ids)
        for zi, t in zip(z, true_ids):
            self._associate_one(zi, int(t))
        if self.keep_history:
            self.pose_history.append(self.poses.copy())
        self.neff_history.append(effective_sample_size(self.weights))

    def step(self, u, ids, z, full: bool = False) -> Estimate:  # ids = true ids, used for scoring only
        self.predict(u)
        self.update(None, z, true_ids=ids)
        est = self.estimate()
        self.resample()
        return est

    def resample(self) -> bool:
        do = self.policy == "always" or (
            self.policy == "neff" and self.neff_history and self.neff_history[-1] < self.neff_threshold * self.N
        )
        if do:
            idx = self.resampler(self.weights, self.rng)
            n = int(self.count.max())
            self.poses = self.poses[idx]
            self.mu[:, :n] = self.mu[idx, :n]
            self.sigma[:, :n] = self.sigma[idx, :n]
            self.creator[:, :n] = self.creator[idx, :n]
            self.count, self.n_match, self.n_wrong = self.count[idx], self.n_match[idx], self.n_wrong[idx]
            self.logw = np.zeros(self.N)
            self.root = self.root[idx]
            self.n_resamples += 1
        else:
            idx = np.arange(self.N)
        if self.keep_history:
            self.parents.append(idx)
        self.distinct_roots.append(int(np.unique(self.root).size))
        return do

    def _associate_one(self, z: np.ndarray, true_id: int) -> None:
        N = self.N
        n = int(self.count.max())
        k_all = np.arange(N)
        best = np.zeros(N, dtype=int)
        d2 = np.full(N, np.inf)
        ll = np.full(N, -np.inf)
        if n:
            m, P = self.mu[:, :n], self.sigma[:, :n]
            pose = self.poses[:, None, :]
            z_hat = observe(pose, m)
            H = observe_jacobian_landmark(pose, m)
            S = H @ P @ np.swapaxes(H, -1, -2) + self.R
            nu = innovation(z, z_hat)
            Si = inv2(S)
            maha = np.einsum("kja,kjab,kjb->kj", nu, Si, nu)
            loglik = gaussian_loglik2(nu, S)
            active = np.arange(n)[None, :] < self.count[:, None]
            loglik = np.where(active, loglik, -np.inf)
            best = np.argmax(loglik, axis=1)
            ll = loglik[k_all, best]
            d2 = np.where(self.count > 0, maha[k_all, best], np.inf)
        match = d2 <= self.gate_match
        new = (d2 > self.gate_new) & (self.count < self.M)
        # Update the matched landmark of each matching particle (algorithm lines 12-18).
        km = k_all[match]
        if km.size:
            s = best[km]
            m, P, pose = self.mu[km, s], self.sigma[km, s], self.poses[km]
            H = observe_jacobian_landmark(pose, m)
            Ht = np.swapaxes(H, -1, -2)
            Q = H @ P @ Ht + self.R
            K = P @ Ht @ inv2(Q)
            nu = innovation(z, observe(pose, m))
            self.mu[km, s] = m + np.einsum("kab,kb->ka", K, nu)
            P_new = (np.eye(2) - K @ H) @ P
            self.sigma[km, s] = 0.5 * (P_new + np.swapaxes(P_new, -1, -2))
            self.n_match[km] += 1
            self.n_wrong[km] += self.creator[km, s] != true_id
        # New landmark for each particle whose best match is too unlikely (algorithm lines 7-10).
        kn = k_all[new]
        if kn.size:
            s = self.count[kn]
            pose = self.poses[kn]
            m = inverse_observe(pose, z)
            Hi = inv2(observe_jacobian_landmark(pose, m))
            self.mu[kn, s] = m
            self.sigma[kn, s] = Hi @ self.R @ np.swapaxes(Hi, -1, -2)
            self.creator[kn, s] = true_id
            self.count[kn] += 1
        self.logw += np.where(match, ll, self.log_p0)

    def estimate(self, full: bool = False) -> Estimate:
        """Pose moments of the particle set. The maps differ in size per particle: see `best_map`."""
        mean, cov = particle_pose_moments(self.poses, self.weights)
        nan = np.full((0, 2), np.nan)
        return Estimate(mean, cov, nan, nan.reshape(0, 2, 2), None, {"n_eff": self.neff_history[-1]})

    def best_map(self) -> tuple[np.ndarray, np.ndarray]:
        """Landmark means and creator ids of the particle with the largest weight."""
        k = self.best_index()
        n = self.count[k]
        return self.mu[k, :n].copy(), self.creator[k, :n].copy()
