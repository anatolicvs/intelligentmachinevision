"""Sheet 09, FastSLAM 1.0 with known correspondences: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 09
Read README.md of this folder first. The functions match solution.py one to one.

The particle set is helpers.Particles: poses (N, 3), mu (N, M, 2), sigma (N, M, 2, 2), seen (M,), logw (N,).
Useful model functions (fundamentals/landmark_slam/models.py, here as helpers.models):
  observe(pose, landmark) -> (range, bearing)          observe_jacobian_landmark(pose, landmark) -> H (2x2)
  inverse_observe(pose, z) -> landmark position         innovation(z, z_hat) -> z - z_hat, bearing wrapped
  inv2(S) -> inverse of 2x2 matrices                    gaussian_loglik2(nu, S) -> log N(nu; 0, S)
All of them work on stacks: pose (N, 3) and landmark (N, 2) give N results.
"""

from __future__ import annotations

import numpy as np  # noqa: F401

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
models, fastslam = helpers.models, helpers.fastslam
ALPHA_SHEET09, MEAS_COV_SHEET09 = helpers.ALPHA_SHEET09, helpers.MEAS_COV_SHEET09


# ---------------------------------------------------------------- (a) sampling
def sample_motion_model(poses, u, alpha, rng) -> np.ndarray:
    """(a): return a new pose for each particle, shape (N, 3).

    Each particle draws its own noisy odometry: rot1 + e1, trans + e2, rot2 + e3, with standard deviations
    alpha1 |rot1| + alpha2 trans, alpha3 trans + alpha4 (|rot1| + |rot2|), alpha1 |rot2| + alpha2 trans.
    Then it moves: x += trans' cos(theta + rot1'), y += trans' sin(theta + rot1'), theta += rot1' + rot2'.
    Draw with rng (a numpy Generator). Trap: the alphas give standard deviations here, not variances.
    """
    raise NotImplementedError("sheet 09, (a): sample the odometry motion model for every particle")


# ---------------------------------------------------------------- (b) landmark EKFs and weights
def init_landmark(poses, z, meas_cov) -> tuple[np.ndarray, np.ndarray]:
    """(b), new landmark: return mu (N, 2) = the landmark position that z = (range, bearing) gives from each pose,
    and sigma (N, 2, 2) = H^-1 Q_t H^-T with H = dh/dlandmark at that position.
    """
    raise NotImplementedError("sheet 09, (b): initialize the EKF of a new landmark")


def update_landmark(poses, mu, sigma, z, meas_cov) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(b), known landmark: return (mu (N, 2), sigma (N, 2, 2), log weight factor (N,)) after the EKF update.

    Q = H Sigma H^T + Q_t, K = Sigma H^T Q^-1, mu += K (z - z_hat), Sigma = (I - K H) Sigma,
    log weight factor = log N(z - z_hat; 0, Q). Trap: wrap the bearing difference (helpers.models.innovation).
    """
    raise NotImplementedError("sheet 09, (b): EKF update of a known landmark and the weight factor")


def eval_sensor_model(particles, ids, z, meas_cov=MEAS_COV_SHEET09) -> None:
    """(b): process the readings of one step in order; change `particles` in place.

    For reading k with landmark id j = ids[k]: if not particles.seen[j], init_landmark and set seen[j];
    else update_landmark and add its log weight factor to particles.logw. Return nothing.
    """
    raise NotImplementedError("sheet 09, (b): update the maps and the weights of all particles")


# ---------------------------------------------------------------- (c) resampling
def stochastic_universal_sampling(weights, rng) -> np.ndarray:
    """(c): return the parent index of each of the N new particles (integer array, shape (N,)).

    weights: N weights that sum to 1. Draw ONE number u_1 in (0, 1/N]; the pointers are u_1 + j/N, j = 0..N-1.
    Particle i gets each pointer that falls in (c_{i-1}, c_i], c = cumulative weights.
    """
    raise NotImplementedError("sheet 09, (c): stochastic universal sampling")


def resample_particles(particles, rng):
    """(c): return a new helpers.Particles: the drawn particles with copies of their maps, all log weights 0.

    Use helpers.normalized_weights(particles.logw). Trap: copy the arrays; the new set must not share them.
    """
    raise NotImplementedError("sheet 09, (c): resample the particles with their maps")
