"""Sheet 07, extended Kalman filter: our reference solution.

Tasks in our words (sheet07.pdf p1-2, private copy):
  Ex 1   Name the three Gaussians of the EKF, explain mu, Sigma, g, G, h, H, Q, R, K, and compare KF and EKF.
         Answer in README.md. Code: `kalman_correct`, the correction that both filters share.
  Ex 2   (a) Derive the Jacobian G_t of the noise-free odometry motion g. (b) Write the prediction step
         with the motion noise Q_t = diag(0.2, 0.2, 0.02).
  Ex 3   (a) Derive the Jacobian H_t of a range-only sensor. (b) Write the correction step with R_t = 0.5 I.

Noise names: this course calls the motion noise Q and the measurement noise R (deck 10 p11, p22; deck 11 p18).
Thrun's book swaps the two letters. The code names them by role: `motion_cov` and `range_var`.

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import numpy as np

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
MOTION_COV_SHEET07 = helpers.MOTION_COV_SHEET07
RANGE_VAR_SHEET07 = helpers.RANGE_VAR_SHEET07


def kalman_correct(mu_bar, sigma_bar, nu, H, R) -> tuple[np.ndarray, np.ndarray]:
    """Ex 1 (b): the correction of the KF and the EKF (deck 10 p22 lines 4-6, deck 11 p18 lines 4-6).

    nu = z - z_hat is the innovation: z - C mu_bar in the KF, z - h(mu_bar) in the EKF. H is C or the Jacobian.
    K = Sigma_bar H^T (H Sigma_bar H^T + R)^-1, mu = mu_bar + K nu, Sigma = (I - K H) Sigma_bar.
    """
    mu_bar = np.asarray(mu_bar, dtype=float)
    sigma_bar = np.asarray(sigma_bar, dtype=float)
    H = np.atleast_2d(np.asarray(H, dtype=float))
    R = np.atleast_2d(np.asarray(R, dtype=float))
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    S = H @ sigma_bar @ H.T + R                     # innovation covariance (deck 11 p23 line 10)
    K = np.linalg.solve(S, H @ sigma_bar).T         # Sigma_bar H^T S^-1, because S and Sigma_bar are symmetric
    mu = mu_bar + K @ nu
    sigma = (np.eye(mu_bar.size) - K @ H) @ sigma_bar
    return mu, 0.5 * (sigma + sigma.T)              # ours: remove round-off asymmetry


def motion_jacobian(mu, u) -> np.ndarray:
    """Ex 2 (a): G_t = dg/dx_{t-1} at the previous mean. u = (rot1, trans, rot2).

    g = (x + trans cos(theta + rot1), y + trans sin(theta + rot1), theta + rot1 + rot2).
    Only the heading column is not trivial: x and y enter g linearly.
    """
    theta, rot1, trans = float(mu[2]), float(u[0]), float(u[1])
    a = theta + rot1
    return np.array([[1.0, 0.0, -trans * np.sin(a)],
                     [0.0, 1.0, trans * np.cos(a)],
                     [0.0, 0.0, 1.0]])


def prediction_step(mu, sigma, u, motion_cov=MOTION_COV_SHEET07) -> tuple[np.ndarray, np.ndarray]:
    """Ex 2 (b): mu_bar = g(u, mu), Sigma_bar = G Sigma G^T + Q (deck 11 p18 lines 2-3). Returns (mu_bar, sigma_bar)."""
    mu = np.asarray(mu, dtype=float)
    G = motion_jacobian(mu, u)                      # at the old mean, before the move
    mu_bar = helpers.motion(mu, np.asarray(u, dtype=float))
    sigma_bar = G @ np.asarray(sigma, dtype=float) @ G.T + np.asarray(motion_cov, dtype=float)
    return mu_bar, sigma_bar


def range_jacobian(mu, landmarks) -> np.ndarray:
    """Ex 3 (a): H_t of the range-only sensor, one row per landmark (k, 3).

    h = sqrt((l_x - x)^2 + (l_y - y)^2), so dh/dx = (x - l_x) / h, dh/dy = (y - l_y) / h, dh/dtheta = 0.
    """
    landmarks = np.atleast_2d(np.asarray(landmarks, dtype=float))
    d = np.asarray(mu, dtype=float)[:2] - landmarks  # (k, 2): robot minus landmark
    r = np.hypot(d[:, 0], d[:, 1])
    return np.column_stack([d[:, 0] / r, d[:, 1] / r, np.zeros(len(r))])


def correction_step(mu_bar, sigma_bar, ids, ranges, landmarks, range_var=RANGE_VAR_SHEET07) -> tuple[np.ndarray, np.ndarray]:
    """Ex 3 (b): correct the belief with all range readings of one step in one update (deck 11 p18 lines 4-6).

    ids: 0-based landmark ids (k,); ranges: measured ranges (k,); landmarks: (M, 2) known positions.
    R = range_var * I (k x k). A step with no reading returns the prediction unchanged.
    """
    mu_bar = np.asarray(mu_bar, dtype=float)
    sigma_bar = np.asarray(sigma_bar, dtype=float)
    ids = np.asarray(ids, dtype=int).reshape(-1)
    if ids.size == 0:
        return mu_bar.copy(), sigma_bar.copy()
    lm = np.asarray(landmarks, dtype=float)[ids]
    z_hat = np.hypot(lm[:, 0] - mu_bar[0], lm[:, 1] - mu_bar[1])   # h(mu_bar), deck 11 p23 line 7 (range row)
    H = range_jacobian(mu_bar, lm)
    nu = np.asarray(ranges, dtype=float).reshape(-1) - z_hat
    mu, sigma = kalman_correct(mu_bar, sigma_bar, nu, H, range_var * np.eye(ids.size))
    mu[2] = helpers.wrap_angle(mu[2])
    return mu, sigma
