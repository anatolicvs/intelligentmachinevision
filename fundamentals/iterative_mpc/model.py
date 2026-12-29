"""Stage 1 and stage 2: the kinematic bicycle model and its linear form.

State   x = [x, y, v, theta]   position (m), speed (m/s), heading (rad)
Input   u = [a, delta]         acceleration (m/s^2), steering angle (rad)

The reference point is the middle of the rear axle. The model has no tire slip.
Source: upstream cvxpy_mpc.py lines 163-176 (docstring of _compute_linear_model_matrices)
and the notebook 1.0-linearised-system-modelling.ipynb, cell 2.
"""

from dataclasses import dataclass

import numpy as np

NX = 4  # number of states
NU = 2  # number of inputs


@dataclass(frozen=True)
class Vehicle:
    """Size and limits of the car. Defaults: upstream config/mpc.yaml, section model.vehicle."""

    wheelbase: float = 0.2965  # m, distance between the axles
    width: float = 0.16  # m
    max_speed: float = 1.5  # m/s
    max_acc: float = 1.0  # m/s^2
    max_d_acc: float = 1.0  # m/s^3, largest change of the acceleration in one second
    max_steer: float = 0.38  # rad
    max_d_steer: float = 0.52  # rad/s, largest change of the steering angle in one second

    @property
    def min_turn_radius(self):
        """Smallest circle that the rear axle can follow: L / tan(max steering angle)."""
        return self.wheelbase / np.tan(self.max_steer)


def f(x, u, wheelbase):
    """Continuous dynamics: the time derivative of the state."""
    _, _, v, theta = x
    a, delta = u
    return np.array([v * np.cos(theta), v * np.sin(theta), a, v * np.tan(delta) / wheelbase])


def step(x, u, dt, wheelbase):
    """One forward Euler step: x_next = x + dt * f(x, u)."""
    return np.asarray(x, dtype=float) + dt * f(x, u, wheelbase)


def rollout(x0, controls, dt, wheelbase):
    """Applies the inputs (2, N) one after the other. Returns the states (4, N+1)."""
    controls = np.asarray(controls, dtype=float)
    states = np.zeros((NX, controls.shape[1] + 1))
    states[:, 0] = x0
    for k in range(controls.shape[1]):
        states[:, k + 1] = step(states[:, k], controls[:, k], dt, wheelbase)
    return states


def jacobians(x_bar, u_bar, wheelbase):
    """Slopes of f at the point (x_bar, u_bar): A = df/dx (4, 4) and B = df/du (4, 2)."""
    v, theta = x_bar[2], x_bar[3]
    delta = u_bar[1]
    A = np.zeros((NX, NX))
    A[0, 2] = np.cos(theta)
    A[0, 3] = -v * np.sin(theta)
    A[1, 2] = np.sin(theta)
    A[1, 3] = v * np.cos(theta)
    A[3, 2] = np.tan(delta) / wheelbase
    B = np.zeros((NX, NU))
    B[2, 0] = 1.0
    B[3, 1] = v / (wheelbase * np.cos(delta) ** 2)
    return A, B


def linearize(x_bar, u_bar, dt, wheelbase):
    """Linear model of one Euler step around the point (x_bar, u_bar).

        x_next ~= Ad x + Bd u + cd
        Ad = I + dt A,   Bd = dt B,   cd = dt (f(x_bar, u_bar) - A x_bar - B u_bar)

    The model is exact at the point itself: Ad x_bar + Bd u_bar + cd = step(x_bar, u_bar).
    """
    x_bar = np.asarray(x_bar, dtype=float)
    u_bar = np.asarray(u_bar, dtype=float)
    A, B = jacobians(x_bar, u_bar, wheelbase)
    Ad = np.eye(NX) + dt * A
    Bd = dt * B
    cd = dt * (f(x_bar, u_bar, wheelbase) - A @ x_bar - B @ u_bar)
    return Ad, Bd, cd


def jacobians_numeric(x_bar, u_bar, wheelbase, eps=1e-6):
    """The same slopes from central differences. The tests compare it with `jacobians`."""
    x_bar = np.asarray(x_bar, dtype=float)
    u_bar = np.asarray(u_bar, dtype=float)
    A = np.zeros((NX, NX))
    B = np.zeros((NX, NU))
    for i in range(NX):
        d = np.zeros(NX)
        d[i] = eps
        A[:, i] = (f(x_bar + d, u_bar, wheelbase) - f(x_bar - d, u_bar, wheelbase)) / (2 * eps)
    for i in range(NU):
        d = np.zeros(NU)
        d[i] = eps
        B[:, i] = (f(x_bar, u_bar + d, wheelbase) - f(x_bar, u_bar - d, wheelbase)) / (2 * eps)
    return A, B


def predict_linear(x0, controls, models):
    """Rolls the linear models forward. `models` is a list of (Ad, Bd, cd), one for each step."""
    controls = np.asarray(controls, dtype=float)
    states = np.zeros((NX, controls.shape[1] + 1))
    states[:, 0] = x0
    for k, (Ad, Bd, cd) in enumerate(models):
        states[:, k + 1] = Ad @ states[:, k] + Bd @ controls[:, k] + cd
    return states
