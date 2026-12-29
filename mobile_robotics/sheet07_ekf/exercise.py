"""Sheet 07, extended Kalman filter: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 07
Read README.md of this folder first. The functions match solution.py one to one.

Noise names: this course calls the motion noise Q and the measurement noise R (deck 10 p22, deck 11 p18).
The code names them by role: `motion_cov` (Q_t) and `range_var` (R_t = range_var * I).
helpers.motion(mu, u) is the noise-free odometry motion g; helpers.wrap_angle wraps an angle to [-pi, pi).
"""

from __future__ import annotations

import numpy as np  # noqa: F401

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
MOTION_COV_SHEET07 = helpers.MOTION_COV_SHEET07
RANGE_VAR_SHEET07 = helpers.RANGE_VAR_SHEET07


def kalman_correct(mu_bar, sigma_bar, nu, H, R) -> tuple[np.ndarray, np.ndarray]:
    """Ex 1 (b): the correction that the KF and the EKF share. Return (mu, sigma).

    nu = z - z_hat (the innovation), H: (k, n), R: (k, k).
    K = Sigma_bar H^T (H Sigma_bar H^T + R)^-1, mu = mu_bar + K nu, Sigma = (I - K H) Sigma_bar.
    Trap: H may come as a 1D row for one reading. Make it 2D (np.atleast_2d).
    """
    raise NotImplementedError("sheet 07, Ex 1b: the Kalman correction (gain, mean, covariance)")


def motion_jacobian(mu, u) -> np.ndarray:
    """Ex 2 (a): return G_t = dg/dx_{t-1} (3x3) at the mean mu = (x, y, theta) for odometry u = (rot1, trans, rot2).

    g = (x + trans cos(theta + rot1), y + trans sin(theta + rot1), theta + rot1 + rot2). Derive it on paper first.
    """
    raise NotImplementedError("sheet 07, Ex 2a: the Jacobian G_t of the odometry motion model")


def prediction_step(mu, sigma, u, motion_cov=MOTION_COV_SHEET07) -> tuple[np.ndarray, np.ndarray]:
    """Ex 2 (b): return (mu_bar, sigma_bar): mu_bar = g(u, mu), Sigma_bar = G Sigma G^T + Q.

    Trap: evaluate G at the old mean, before you move it.
    """
    raise NotImplementedError("sheet 07, Ex 2b: the EKF prediction step")


def range_jacobian(mu, landmarks) -> np.ndarray:
    """Ex 3 (a): return H_t of the range-only sensor, one row per landmark: shape (k, 3).

    landmarks: (k, 2) positions of the observed landmarks. h = distance from (x, y) to the landmark.
    """
    raise NotImplementedError("sheet 07, Ex 3a: the Jacobian H_t of the range-only sensor")


def correction_step(mu_bar, sigma_bar, ids, ranges, landmarks, range_var=RANGE_VAR_SHEET07) -> tuple[np.ndarray, np.ndarray]:
    """Ex 3 (b): return (mu, sigma) after all range readings of one step.

    ids: 0-based landmark ids (k,); ranges: (k,); landmarks: (M, 2); R = range_var * I (k x k).
    Trap 1: a step with no reading must return the prediction unchanged.
    Trap 2: wrap the heading of the result with helpers.wrap_angle.
    """
    raise NotImplementedError("sheet 07, Ex 3b: the EKF correction step with range-only readings")
