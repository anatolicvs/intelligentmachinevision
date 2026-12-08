"""The filter: an iterated error-state Kalman filter on SO(3) x R^15.

The state is the pose and the motion of the IMU: rotation R, position p, velocity v,
gyro bias b_g, accelerometer bias b_a and gravity g, all in the world frame of the start.
The error has 18 numbers in the order [p, theta, v, b_g, b_a, g]. A rotation error theta
acts on the right: R_true = R @ exp(theta).

The IMU moves the state forward ("propagate"). The LiDAR residuals pull it back
("iterated_update"). Equations: Xu and Zhang, "FAST-LIO", arXiv 2010.08196, Section III-C,
which GenZ-LIO uses without change (arXiv 2603.16273v3, Section V-E).
"""

# Upstream pointers (cocel-postech/genz-lio at commit 51527d0, folder cpp/genz_lio/core/).
# They help the reader to find the same step there. They are not the origin of this code.
#   ImuProcessor.cpp:124-184         forward propagation
#   FilterUpdate.hpp                 update with rollback (not in this lesson)
#   3rdparty/IKFoM_toolkit/esekfom/esekfom.hpp (outside core/)   the iterated update

from dataclasses import dataclass, field

import numpy as np

from . import so3

P_, TH, V_, BG, BA, G_ = (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15), slice(15, 18))


@dataclass
class State:
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    bg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ba: np.ndarray = field(default_factory=lambda: np.zeros(3))
    g: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -9.81]))

    def copy(self):
        return State(self.R.copy(), self.p.copy(), self.v.copy(), self.bg.copy(), self.ba.copy(), self.g.copy())


def boxplus(x, d):
    """The state x moved by the error vector d."""
    return State(x.R @ so3.exp(d[TH]), x.p + d[P_], x.v + d[V_], x.bg + d[BG], x.ba + d[BA], x.g + d[G_])


def boxminus(x, y):
    """The error vector d with y boxplus d = x."""
    return np.concatenate([x.p - y.p, so3.log(y.R.T @ x.R), x.v - y.v, x.bg - y.bg, x.ba - y.ba, x.g - y.g])


@dataclass(frozen=True)
class ImuModel:
    """Noise of one IMU sample as the filter assumes it. Our numbers, larger than the simulated noise."""

    gyro_sigma: float = 1.0e-2       # rad/s
    accel_sigma: float = 1.0e-1      # m/s^2
    gyro_bias_walk: float = 1.0e-5   # rad/s per step
    accel_bias_walk: float = 3.0e-4  # m/s^2 per step


def propagate(x, P, gyro, accel, dt, model=ImuModel()):
    """One IMU step of length dt. Returns the new state and the new covariance.

    R <- R exp((gyro - b_g) dt),  v <- v + (R (accel - b_a) + g) dt,  p <- p + v dt + a dt^2 / 2.
    """
    w = gyro - x.bg
    a = accel - x.ba
    acc_world = x.R @ a + x.g
    step = so3.exp(w * dt)
    F = np.eye(18)
    F[P_, TH] = -0.5 * x.R @ so3.hat(a) * dt**2
    F[P_, V_] = np.eye(3) * dt
    F[P_, BA] = -0.5 * x.R * dt**2
    F[P_, G_] = 0.5 * np.eye(3) * dt**2
    F[TH, TH] = step.T
    F[TH, BG] = -so3.right_jacobian(w * dt) * dt
    F[V_, TH] = -x.R @ so3.hat(a) * dt
    F[V_, BA] = -x.R * dt
    F[V_, G_] = np.eye(3) * dt
    Q = np.zeros((18, 18))
    Q[TH, TH] = np.eye(3) * (model.gyro_sigma * dt) ** 2
    Q[V_, V_] = np.eye(3) * (model.accel_sigma * dt) ** 2
    Q[BG, BG] = np.eye(3) * model.gyro_bias_walk**2
    Q[BA, BA] = np.eye(3) * model.accel_bias_walk**2
    new = State(x.R @ step, x.p + x.v * dt + 0.5 * acc_world * dt**2, x.v + acc_world * dt,
                x.bg.copy(), x.ba.copy(), x.g.copy())
    return new, F @ P @ F.T + Q


def map_cost(x, x_pred, P_pred, z, weights):
    """The cost that the update makes small: prior term plus the weighted squares of the residuals."""
    d = boxminus(x, x_pred)
    return float(d @ np.linalg.solve(P_pred, d) + np.sum(weights * z**2))


def iterated_update(x_pred, P_pred, measure, max_iterations=4, tolerance=1.0e-4):
    """Iterated Kalman update with scalar residuals of known variance.

    measure(x) returns (z, H, weights): the residuals (M,), their Jacobian (M, 6) to the
    errors [p, theta] and the inverse variances (M,). The residuals do not depend on the
    other 12 error components.

    Each pass makes the residuals linear at the newest estimate x and solves
        K = (H^T R^-1 H + P^-1)^-1 H^T R^-1
        x <- x boxplus ( -K z - (I - K H) J^-1 (x boxminus x_pred) )
    with P = J^-1 P_pred J^-T. J is the derivative of (x boxplus d) boxminus x_pred to d.
    Returns the state, its covariance and the number of passes.
    """
    x = x_pred.copy()
    I = np.eye(18)
    KH = np.zeros((18, 18))
    P = P_pred
    passes = 0
    for passes in range(1, max_iterations + 1):
        z, H, weights = measure(x)
        d_prior = boxminus(x, x_pred)
        J_inv = np.eye(18)
        J_inv[TH, TH] = so3.right_jacobian(d_prior[TH])
        P = J_inv @ P_pred @ J_inv.T
        A = np.zeros((18, 18))
        b = np.zeros(18)
        A[:6, :6] = H.T @ (weights[:, None] * H)
        b[:6] = H.T @ (weights * z)
        S = A + np.linalg.inv(P)
        Kz = np.linalg.solve(S, b)
        KH = np.linalg.solve(S, A)
        dx = -Kz - (I - KH) @ (J_inv @ d_prior)
        x = boxplus(x, dx)
        if np.linalg.norm(dx) < tolerance:
            break
    P_post = (I - KH) @ P
    return x, 0.5 * (P_post + P_post.T), passes
