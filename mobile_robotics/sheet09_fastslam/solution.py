"""Sheet 09, FastSLAM 1.0 with known correspondences: our reference solution.

Tasks in our words (sheet09.pdf p1-2, private copy; algorithm listing fastSLAM_algorithm.pdf p2-4):
  (a) Move each particle by the odometry plus its own noise, alpha = (0.1, 0.1, 0.05, 0.05).
  (b) For each reading: start the 2x2 EKF of a new landmark, or update the EKF of a known landmark and
      multiply the weight of the particle by the likelihood of the reading. Measurement noise Q_t = diag(1.0, 0.1).
  (c) Draw a new particle set with stochastic universal sampling. Copy the maps of the drawn particles.
  Each task also asks: how is this step different from the particle filter for localization? See README.md.

The deep lesson fundamentals/landmark_slam/ has the full filter. Where a task is one function there, we import it:
  (a) models.sample_motion (models.py:54)    (c) fastslam.low_variance_resample (fastslam.py:35)
  (b) uses the model functions of models.py: observe, its Jacobian, the inverse model, the Gaussian log likelihood.
Noise names: sheet 09 calls the measurement noise Q_t. Deck 10 p22 and sheet 07 call it R_t. The code says meas_cov.

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import numpy as np

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
models, fastslam = helpers.models, helpers.fastslam
ALPHA_SHEET09, MEAS_COV_SHEET09 = helpers.ALPHA_SHEET09, helpers.MEAS_COV_SHEET09


# ---------------------------------------------------------------- (a) sampling
def sample_motion_model(poses, u, alpha, rng) -> np.ndarray:
    """(a): a new pose for each particle (N, 3): odometry u = (rot1, trans, rot2) plus noise of std
    alpha1 |rot1| + alpha2 trans, alpha3 trans + alpha4 (|rot1| + |rot2|), alpha1 |rot2| + alpha2 trans (deck 06 p24)."""
    return models.sample_motion(np.atleast_2d(poses), u, alpha, rng)


# ---------------------------------------------------------------- (b) landmark EKFs and weights
def init_landmark(poses, z, meas_cov) -> tuple[np.ndarray, np.ndarray]:
    """(b) new landmark, algorithm p2 lines 7-9: mu = h^-1(z, x), Sigma = H^-1 Q_t H^-T, for every particle.

    poses (N, 3), z = (range, bearing). Returns mu (N, 2) and sigma (N, 2, 2).
    """
    m = models.inverse_observe(poses, np.asarray(z, dtype=float))
    Hi = models.inv2(models.observe_jacobian_landmark(poses, m))
    return m, Hi @ np.asarray(meas_cov, dtype=float) @ np.swapaxes(Hi, -1, -2)


def update_landmark(poses, mu, sigma, z, meas_cov) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(b) known landmark, algorithm p4 lines 12-18, for every particle at once.

    z_hat = h(mu, x); H = dh/dlandmark; Q = H Sigma H^T + Q_t; K = Sigma H^T Q^-1;
    mu += K (z - z_hat) with the bearing difference wrapped; Sigma = (I - K H) Sigma;
    log weight factor = log N(z - z_hat; 0, Q). Returns mu (N, 2), sigma (N, 2, 2), log_w (N,).
    """
    z_hat = models.observe(poses, mu)
    H = models.observe_jacobian_landmark(poses, mu)
    Ht = np.swapaxes(H, -1, -2)
    Q = H @ sigma @ Ht + np.asarray(meas_cov, dtype=float)
    K = sigma @ Ht @ models.inv2(Q)
    nu = models.innovation(np.asarray(z, dtype=float), z_hat)
    mu_new = mu + np.einsum("kab,kb->ka", K, nu)
    P = (np.eye(2) - K @ H) @ sigma
    return mu_new, 0.5 * (P + np.swapaxes(P, -1, -2)), models.gaussian_loglik2(nu, Q)


def eval_sensor_model(particles, ids, z, meas_cov=MEAS_COV_SHEET09) -> None:
    """(b): all readings of one step, in file order. Updates the maps and the log weights of `particles` in place.

    A new landmark multiplies every weight by the same constant p0 (algorithm p2 line 10). The constant cancels
    when the weights are normalized, so the log weights stay unchanged.
    """
    for j, zj in zip(np.asarray(ids, dtype=int), np.asarray(z, dtype=float).reshape(-1, 2)):
        if not particles.seen[j]:
            particles.mu[:, j], particles.sigma[:, j] = init_landmark(particles.poses, zj, meas_cov)
            particles.seen[j] = True
        else:
            particles.mu[:, j], particles.sigma[:, j], logw = update_landmark(
                particles.poses, particles.mu[:, j], particles.sigma[:, j], zj, meas_cov)
            particles.logw += logw


# ---------------------------------------------------------------- (c) resampling
def stochastic_universal_sampling(weights, rng) -> np.ndarray:
    """(c): parent index of each new particle (N,). One random number u_1 in (0, 1/N], pointers u_1 + (j - 1)/N
    on the cumulative weights (deck 09 p25). Imported from fundamentals/landmark_slam/fastslam.py:35."""
    return fastslam.low_variance_resample(weights, rng)


def resample_particles(particles, rng):
    """(c): a new particle set. Each drawn particle brings a copy of its whole map (deck 14 p26: O(N M)).
    The new particles have equal weights (log weight 0)."""
    idx = stochastic_universal_sampling(helpers.normalized_weights(particles.logw), rng)
    return helpers.Particles(particles.poses[idx].copy(), particles.mu[idx].copy(), particles.sigma[idx].copy(),
                             particles.seen.copy(), np.zeros(len(idx)))
