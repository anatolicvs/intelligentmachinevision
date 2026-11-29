"""Ergodic trajectory optimization with iLQR. Paper section 4.4.2, equations (4.49) to (4.56), pages 60-62.

Plain words. SMC decides one step at a time. Trajectory optimization looks at the complete path of T seconds
and bends all of it, again and again, until its time average fits the target.

The ergodic metric is not a sum of one cost for each time step (page 62), so the standard iLQR of
fundamentals/closed_loop/ilqr.py does not fit: its cost is fixed to a quadratic distance to one goal state.
The paper method needs only the gradient of the metric at each point of the path:

    a_t = (2/T) sum_k lam_k (phi_k - c_k) grad f_k(s(t))          equation (4.56)

Each iteration then solves one LQR problem for the change v of the controls and the change z of the states:

    minimize  sum_t  a_t'z_t + b_t'v_t + z_t'Qz z_t + v_t'Rv v_t      equation (4.54)
    subject to  z_{t+1} = A_t z_t + B_t v_t,  z_0 = 0                  equations (4.49), (4.50)

We REUSE the solver of this LQR problem: `fundamentals.closed_loop.lqr.lqr_affine` (affine LQR with linear
cost terms, PoRA section 3.2). The step length comes from a backtracking line search (page 61).

Ours, not from the paper: the discrete-time form, the soft wall for the rectangle, the soft penalty for the
control limits, and the stop rule.

Idea shown in: third_party/ergodic-control-sandbox/notebooks/ilqr_ergodic_control.ipynb, cells 2, 4, 5 and 13.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from fundamentals.closed_loop.lqr import lqr_affine, riccati_step, tracking_control
from fundamentals.ergodic_control.metric import FourierBasis


@dataclass
class ErgodicCost:
    """J(x, u) = w_erg * D_normalized + effort + wall penalty + limit penalty."""

    basis: FourierBasis
    target_coefficients: np.ndarray
    system: object
    dt: float
    w_erg: float = 1.0
    r_control: float = 1e-3       # weight of 1/2 |u|^2 dt
    w_wall: float = 10.0          # weight of the soft wall
    wall_margin: float = 0.1      # meters inside the rectangle where the wall starts
    w_limit: float = 50.0         # weight of the soft control (and speed) limit

    def _limit_penalty(self, us, xs):
        """w_limit * mean of (relative excess over the limit)^2, and its gradients for us and xs."""
        steps = len(us)
        grad_u, grad_x = np.zeros_like(us), np.zeros_like(xs)
        name = self.system.name

        def norm_excess(vectors, limit):
            norms = np.linalg.norm(vectors, axis=1)
            excess = np.maximum(norms / limit - 1.0, 0.0)
            direction = vectors / np.maximum(norms, 1e-12)[:, None]
            return float(np.sum(excess**2)) / steps, 2.0 / steps * (excess / limit)[:, None] * direction

        if name == "single_integrator":
            value, grad_u = norm_excess(us, self.system.v_max)
        elif name == "double_integrator":
            value, grad_u = norm_excess(us, self.system.a_max)
            speed_value, grad_speed = norm_excess(xs[1:, 2:], self.system.v_max)
            value += speed_value
            grad_x[1:, 2:] = grad_speed
        else:
            limits = np.array([self.system.v_max, self.system.w_max])
            excess = np.maximum(np.abs(us) / limits - 1.0, 0.0)
            value = float(np.sum(excess**2)) / steps
            grad_u = 2.0 / steps * excess / limits * np.sign(us)
        return self.w_limit * value, self.w_limit * grad_u, self.w_limit * grad_x

    def value_and_gradients(self, xs, us):
        """Returns (J, parts, a, b). a has shape (N + 1, n), b has shape (N, m)."""
        xs, us = np.asarray(xs), np.asarray(us)
        steps = len(us)
        points = xs[1:, :2]
        metric, grad_points = self.basis.metric_gradient(points, self.target_coefficients, normalized=True)
        a = np.zeros_like(xs)
        a[1:, :2] = self.w_erg * grad_points                       # equation (4.56), discrete form

        effort = 0.5 * self.r_control * self.dt * float(np.sum(us**2))
        b = self.r_control * self.dt * us

        lower = self.basis.lower + self.wall_margin
        upper = self.basis.upper - self.wall_margin
        below = np.maximum(lower - points, 0.0)
        above = np.maximum(points - upper, 0.0)
        wall = self.w_wall / steps * float(np.sum(below**2 + above**2))
        a[1:, :2] += self.w_wall / steps * 2.0 * (above - below)

        limit, grad_u, grad_x = self._limit_penalty(us, xs)
        a += grad_x
        b = b + grad_u

        total = self.w_erg * metric + effort + wall + limit
        return total, {"metric": metric, "effort": effort, "wall": wall, "limit": limit}, a, b

    def value(self, xs, us) -> float:
        return self.value_and_gradients(xs, us)[0]


@dataclass
class IlqrResult:
    states: np.ndarray
    controls: np.ndarray
    costs: list = field(default_factory=list)       # J after each accepted iteration
    metrics: list = field(default_factory=list)     # normalized ergodic metric after each iteration
    step_lengths: list = field(default_factory=list)
    iterations: int = 0
    seconds: float = 0.0


def rollout(system, x0, us, dt) -> np.ndarray:
    """The states for the controls `us`. No limits and no walls: the optimizer must see smooth dynamics."""
    xs = np.empty((len(us) + 1, system.n))
    xs[0] = x0
    for t, u in enumerate(us):
        xs[t + 1] = xs[t] + dt * system.f(xs[t], u)
    return xs


def descent_direction(system, xs, us, a, b, dt, q_z: float, r_v: float):
    """Solves the LQR problem (4.54) with `lqr_affine`. Returns (v, z, slope).

    slope = sum_t a_t'z_t + b_t'v_t is the first-order change of J for a full step. It is negative.
    """
    steps, n, m = len(us), system.n, system.m
    A, B = zip(*[system.jacobians(xs[t], us[t], dt) for t in range(steps)])
    Q = [2.0 * q_z * np.eye(n)] * steps          # lqr_affine uses 1/2 z'Qz, the paper uses z'Qz
    R = [2.0 * r_v * np.eye(m)] * steps
    S = [np.zeros((n, m))] * steps
    c = [np.zeros(n)] * steps
    Ks, ks = lqr_affine(list(A), list(B), c, Q, R, S, list(a[:steps]), list(b), Q[0], a[steps])
    z = np.zeros((steps + 1, n))
    v = np.zeros((steps, m))
    for t in range(steps):
        v[t] = -Ks[t] @ z[t] - ks[t]
        z[t + 1] = A[t] @ z[t] + B[t] @ v[t]
    slope = float(np.sum(a * z) + np.sum(b * v))
    return v, z, slope


def ergodic_ilqr(cost: ErgodicCost, x0, u_init, max_iters: int = 150, q_z: float = 1e-3, r_v: float = 1e-3,
                 tol: float = 1e-5, armijo: float = 1e-4, max_halvings: int = 14, callback=None) -> IlqrResult:
    """Optimizes the controls `u_init` (shape (N, m)) for the ergodic cost. Returns the best trajectory."""
    system, dt = cost.system, cost.dt
    us = np.array(u_init, dtype=float)
    xs = rollout(system, x0, us, dt)
    J, parts, a, b = cost.value_and_gradients(xs, us)
    result = IlqrResult(xs, us, [J], [parts["metric"]])
    start = time.perf_counter()
    for iteration in range(1, max_iters + 1):
        v, _, slope = descent_direction(system, xs, us, a, b, dt, q_z, r_v)
        alpha, accepted = 1.0, False
        for _ in range(max_halvings):
            new_us = us + alpha * v
            new_xs = rollout(system, x0, new_us, dt)
            new_J = cost.value(new_xs, new_us)
            if np.isfinite(new_J) and new_J <= J + armijo * alpha * slope:      # backtracking line search
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        improvement = J - new_J
        us, xs = new_us, new_xs
        J, parts, a, b = cost.value_and_gradients(xs, us)
        result.costs.append(J)
        result.metrics.append(parts["metric"])
        result.step_lengths.append(alpha)
        result.iterations = iteration
        if callback is not None:
            callback(iteration, xs, us, parts)
        if improvement < tol * max(1.0, abs(J)):
            break
    result.states, result.controls = xs, us
    result.seconds = time.perf_counter() - start
    return result


def initial_controls(system, x0, steps: int, dt: float, kind: str = "drift", target=None) -> np.ndarray:
    """A simple first guess for the controls.

    drift   move slowly and straight toward `target`, so the path is one short line.
    circle  differential drive only: constant speed and turn rate (the idea of notebook cell 14).
    zero    all controls zero.
    """
    us = np.zeros((steps, system.m))
    if kind == "circle" and system.name == "lime_diff_drive":
        us[:, 0], us[:, 1] = 0.6 * system.v_max, 0.6 * system.v_max / 1.0     # a circle of radius 1 m
        return us
    if kind == "zero" or target is None:
        return us
    offset = np.asarray(target, dtype=float) - np.asarray(x0[:2], dtype=float)
    distance = np.linalg.norm(offset)
    if distance < 1e-9:
        return us
    horizon = steps * dt
    if system.name == "single_integrator":
        us[:] = offset / horizon
    elif system.name == "double_integrator":
        half = steps // 2                                  # accelerate, then brake: the robot stops at the target
        accel = 4.0 * offset / horizon**2
        us[:half], us[half:] = accel, -accel
    else:
        heading_error = np.arctan2(offset[1], offset[0]) - x0[2]
        turn_steps = max(1, steps // 10)
        us[:turn_steps, 1] = ((heading_error + np.pi) % (2 * np.pi) - np.pi) / (turn_steps * dt)
        us[turn_steps:, 0] = distance / ((steps - turn_steps) * dt)
    return us


class PlanTracker:
    """Follows a planned trajectory with feedback:  u = u_plan - K (x - x_plan).

    The gains come from the Riccati recursion along the plan (`closed_loop.lqr.riccati_step`), and the law is
    `closed_loop.lqr.tracking_control` (PoRA section 3.2.2). Without feedback, a small model error
    (for example a clipped control) moves the robot away from the plan, and the error grows.
    """

    def __init__(self, system, states, controls, dt: float, q_weight: float = 10.0, r_weight: float = 1.0):
        self.system, self.states, self.controls = system, np.asarray(states), np.asarray(controls)
        steps, n, m = len(controls), system.n, system.m
        Q, R = q_weight * np.eye(n), r_weight * np.eye(m)
        P = Q
        self.gains = np.zeros((steps, m, n))
        for t in reversed(range(steps)):
            A, B = system.jacobians(self.states[t], self.controls[t], dt)
            self.gains[t], P = riccati_step(A, B, Q, R, P)

    def control(self, k: int, x) -> np.ndarray:
        k = min(k, len(self.controls) - 1)
        error_state = np.array(x, dtype=float)
        if self.system.name == "lime_diff_drive":            # the heading error must stay in [-pi, pi)
            nominal = self.states[k]
            error_state[2] = nominal[2] + (x[2] - nominal[2] + np.pi) % (2.0 * np.pi) - np.pi
        return tracking_control(self.controls[k], self.gains[k], error_state, self.states[k])
