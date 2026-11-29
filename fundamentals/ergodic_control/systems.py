"""Three robot models for ergodic control, and one loop that simulates each controller.

Plain words. The same room is driven by three models of one robot:
    SingleIntegrator   you command the velocity (paper page 68, "first-order integrator")
    DoubleIntegrator   you command the acceleration (paper page 68, "second-order integrator")
    LimeDiffDrive      you command forward speed and turn rate of the TurtleBot3 Lime

The Lime model uses the wheel geometry and the limits of isaac-sim/lime_lab (constants.py, kinematics.py):
each command goes through `diff_drive_inverse` (clips the wheel speeds) and `diff_drive_forward`.
The Euler step is `fundamentals.closed_loop.systems.euler_step`.

`fundamentals.closed_loop.systems.unicycle` is a different model: its input is the acceleration, not the speed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from fundamentals.closed_loop.systems import euler_step
from fundamentals.ergodic_control.maps import lime_modules


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class SingleIntegrator:
    """State [x, y]. Control [vx, vy] with norm at most v_max.  x' = u."""

    name, n, m = "single_integrator", 2, 2

    def __init__(self, v_max: float = 0.35):
        self.v_max = v_max

    def f(self, x, u):
        return np.asarray(u, dtype=float)

    def clip(self, x, u):
        u = np.asarray(u, dtype=float)
        norm = np.linalg.norm(u)
        return u if norm <= self.v_max else u * (self.v_max / norm)

    def step(self, x, u, dt):
        return euler_step(self.f, x, u, dt)

    def jacobians(self, x, u, dt):
        return np.eye(2), dt * np.eye(2)

    def initial_state(self, position, heading: float = 0.0):
        return np.array(position, dtype=float)


class DoubleIntegrator:
    """State [x, y, vx, vy]. Control [ax, ay] with norm at most a_max. The speed stays at most v_max."""

    name, n, m = "double_integrator", 4, 2

    def __init__(self, a_max: float = 0.5, v_max: float = 0.35):
        self.a_max, self.v_max = a_max, v_max

    def f(self, x, u):
        return np.concatenate([x[2:], np.asarray(u, dtype=float)])

    def clip(self, x, u):
        u = np.asarray(u, dtype=float)
        norm = np.linalg.norm(u)
        return u if norm <= self.a_max else u * (self.a_max / norm)

    def step(self, x, u, dt):
        nxt = euler_step(self.f, x, u, dt)
        speed = np.linalg.norm(nxt[2:])
        if speed > self.v_max:                    # the speed cap of the real base
            nxt[2:] *= self.v_max / speed
        return nxt

    def jacobians(self, x, u, dt):
        A = np.eye(4)
        A[0, 2] = A[1, 3] = dt
        B = np.zeros((4, 2))
        B[2, 0] = B[3, 1] = dt
        return A, B

    def initial_state(self, position, heading: float = 0.0):
        return np.array([position[0], position[1], 0.0, 0.0], dtype=float)


class LimeDiffDrive:
    """State [x, y, theta]. Control [v, omega]. The TurtleBot3 Lime base as a kinematic unicycle.

    x' = v cos(theta),  y' = v sin(theta),  theta' = omega.
    Limits: lime_lab.constants MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED and MAX_WHEEL_SPEED.
    """

    name, n, m = "lime_diff_drive", 3, 2

    def __init__(self, v_max: float | None = None, w_max: float | None = None):
        constants, kinematics, _ = lime_modules()
        self._kin = kinematics
        self.v_max = constants.MAX_LINEAR_SPEED if v_max is None else v_max
        self.w_max = constants.MAX_ANGULAR_SPEED if w_max is None else w_max
        self.wheel_radius, self.wheel_base = constants.WHEEL_RADIUS, constants.WHEEL_BASE

    def f(self, x, u):
        return np.array([u[0] * np.cos(x[2]), u[0] * np.sin(x[2]), u[1]])

    def clip(self, x, u):
        v = float(np.clip(u[0], -self.v_max, self.v_max))
        w = float(np.clip(u[1], -self.w_max, self.w_max))
        left, right = self._kin.diff_drive_inverse(v, w)      # clips the wheel speeds
        return np.array(self._kin.diff_drive_forward(left, right))

    def step(self, x, u, dt):
        return euler_step(self.f, x, u, dt)

    def jacobians(self, x, u, dt):
        A = np.eye(3)
        A[0, 2] = -dt * u[0] * np.sin(x[2])
        A[1, 2] = dt * u[0] * np.cos(x[2])
        B = np.array([[dt * np.cos(x[2]), 0.0], [dt * np.sin(x[2]), 0.0], [0.0, dt]])
        return A, B

    def initial_state(self, position, heading: float = 0.0):
        return np.array([position[0], position[1], heading], dtype=float)


    def steer(self, x, direction, gain: float = 3.0, speed: float | None = None):
        """Turns a wanted direction of motion into [v, omega] (ours; the paper gives no law for this robot).

        omega = gain * heading error. v = speed * max(0, cos(heading error)): the robot drives forward only,
        and it slows down while it turns toward the direction.
        """
        speed = self.v_max if speed is None else speed
        error = wrap_angle(np.arctan2(direction[1], direction[0]) - x[2])
        return np.array([speed * max(0.0, np.cos(error)), gain * error])


def make_system(name: str):
    if name == "single_integrator":
        return SingleIntegrator()
    if name == "double_integrator":
        return DoubleIntegrator()
    if name == "lime_diff_drive":
        return LimeDiffDrive()
    raise ValueError(f"unknown system: {name}")


@dataclass
class Rollout:
    states: np.ndarray        # (N + 1, n)
    controls: np.ndarray      # (N, m) the controls after the limits
    dt: float
    compute_seconds: float    # time inside the controller
    blocked_steps: int        # steps that a wall or an obstacle stopped

    @property
    def positions(self) -> np.ndarray:
        """The task-space points of the metric: positions after each step (the start point is not counted)."""
        return self.states[1:, :2]

    @property
    def path_length(self) -> float:
        return float(np.sum(np.linalg.norm(np.diff(self.states[:, :2], axis=0), axis=1)))

    @property
    def effort(self) -> float:
        """Mean of |u|^2 over time. The unit depends on the system (velocity, acceleration, or [v, omega])."""
        return float(np.mean(np.sum(self.controls**2, axis=1)))


def drive(system, x, direction, steer_gain: float = 3.0, speed: float | None = None) -> np.ndarray:
    """The control that moves the robot along a unit direction at full speed. Used by HEDAC and the baselines."""
    direction = np.asarray(direction, dtype=float)
    if not direction.any():
        return np.zeros(system.m)
    speed = system.v_max if speed is None else speed
    if system.name == "single_integrator":
        return speed * direction
    if system.name == "double_integrator":
        return (speed * direction - x[2:]) / 0.5          # reach the wanted velocity in about 0.5 s
    return system.steer(x, direction, gain=steer_gain, speed=speed)


def simulate(system, controller, x0, steps: int, dt: float, workspace=None, lower=None, upper=None,
             on_step=None) -> Rollout:
    """Runs `controller.control(k, x) -> u` for `steps` steps. `on_step(k, x)` runs after each step.

    A step that would leave the rectangle [lower, upper] or enter a cell that is not free does not move the
    position. The loop then tries the x part and the y part of the step alone (the robot slides on the wall).
    For the double integrator the velocity is set to zero on a blocked axis.
    """
    x = np.array(x0, dtype=float)
    states, controls = [x.copy()], []
    compute, blocked = 0.0, 0
    if workspace is not None:
        lower = workspace.grid.lower if lower is None else lower
        upper = workspace.grid.upper if upper is None else upper

    def allowed(p):
        if lower is not None and (np.any(p < lower) or np.any(p > upper)):
            return False
        return workspace is None or workspace.is_free(p)

    for k in range(steps):
        tic = time.perf_counter()
        u = np.atleast_1d(np.asarray(controller.control(k, x), dtype=float))
        compute += time.perf_counter() - tic
        u = system.clip(x, u)
        nxt = system.step(x, u, dt)
        if not allowed(nxt[:2]):
            blocked += 1
            slide_x = np.array([nxt[0], x[1]])
            slide_y = np.array([x[0], nxt[1]])
            if allowed(slide_x):
                nxt[:2] = slide_x
                if system.n == 4:
                    nxt[3] = 0.0
            elif allowed(slide_y):
                nxt[:2] = slide_y
                if system.n == 4:
                    nxt[2] = 0.0
            else:
                nxt[:2] = x[:2]
                if system.n == 4:
                    nxt[2:] = 0.0
        x = nxt
        states.append(x.copy())
        controls.append(u)
        if on_step is not None:
            on_step(k, x)
    return Rollout(np.array(states), np.array(controls), dt, compute, blocked)
