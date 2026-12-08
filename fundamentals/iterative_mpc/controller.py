"""Stages 3 to 6: the quadratic program, the iteration and the corridor.

One control cycle:

    1. Guess the states and the inputs of the whole horizon.
    2. Make one linear model for each step of the guess.
    3. Solve one quadratic program (QP) with these models.
    4. Take the solution as the new guess. Go to step 2, or stop.

The QP is built once with CVXPY parameters. Each cycle only writes new numbers
into the parameters. Source: upstream cvxpy_mpc.py, `_make_mpc_problem` (line 265)
and `solve` (line 344).
"""

import time
from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from .model import NU, NX, Vehicle, linearize, step
from .scene import corridor_bounds


@dataclass(frozen=True)
class MpcConfig:
    """Defaults: upstream config/mpc.yaml, section controller."""

    horizon_time: float = 5.0  # s, how far one plan looks ahead
    dt: float = 0.2  # s, the length of one step of the plan
    # Error weights in the order: along-track, cross-track, speed, heading.
    state_cost: tuple = (10.0, 50.0, 30.0, 30.0)
    final_state_cost: tuple = (10.0, 50.0, 30.0, 30.0)
    input_cost: tuple = (10.0, 10.0)  # acceleration, steering angle
    input_rate_cost: tuple = (10.0, 10.0)  # change of each input between two steps
    safety_margin: float = 0.15  # m, extra distance to an obstacle and to the lane edge
    slack_penalty: float = 1.0e4  # price for each meter outside the corridor
    track_half_width: float = 0.80  # m from the path to the lane edge; 0 means no lane
    slack: str = "linear"  # "linear", "quadratic" or "hard" (no slack)

    @property
    def horizon(self):
        """N, the number of steps of one plan."""
        return int(round(self.horizon_time / self.dt))


@dataclass
class Plan:
    """The result of one control cycle."""

    x: np.ndarray  # (4, N+1) planned states, or None when the solver failed
    u: np.ndarray  # (2, N) planned inputs; the car gets only u[:, 0]
    ok: bool  # False: the solver found no solution and the plan is a brake
    status: str  # solver status of the last QP
    iterations: int  # number of QPs solved in this cycle
    changes: list  # largest state change of each iteration against its guess
    solve_time: float  # s, wall time of the cycle
    solver_time: float  # s, the part of it that the QP solver itself used
    cost: float  # value of the QP objective of the last iteration
    slack: np.ndarray  # (N+1,) corridor violation of each step, m
    bounds: np.ndarray  # (2, N+1) lower and upper side distance of the corridor


class IterativeMpc:
    """Path-tracking MPC for the kinematic bicycle, with one QP for each iteration."""

    def __init__(self, vehicle=None, config=None):
        self.vehicle = vehicle or Vehicle()
        self.config = config or MpcConfig()
        self.dt = self.config.dt
        self.horizon = self.config.horizon
        self.clearance = self.vehicle.width / 2.0 + self.config.safety_margin
        half_width = self.config.track_half_width
        # Without a lane the bound is far away, so it never acts.
        self.track_inner = max(half_width - self.clearance, 0.0) if half_width > 0.0 else 1000.0
        self._previous = None  # (states, inputs) of the last plan: the next guess
        self._last_input = np.zeros(NU)  # the input that the car got in the last cycle
        self._fresh = True  # True: the next QP starts the solver from zero
        self.build_time = 0.0
        self._build()

    # ------------------------------------------------------------------ the QP

    def _build(self):
        t0 = time.perf_counter()
        N, cfg, car = self.horizon, self.config, self.vehicle
        X = cp.Variable((NX, N + 1), name="states")
        U = cp.Variable((NU, N), name="inputs")

        # Parameters: the numbers that change from cycle to cycle.
        p = {
            "x0": cp.Parameter(NX, name="x0"),
            "u_last": cp.Parameter(NU, name="u_last"),
            "A": [cp.Parameter((NX, NX), name=f"A_{k}") for k in range(N)],
            "B": [cp.Parameter((NX, NU), name=f"B_{k}") for k in range(N)],
            "c": [cp.Parameter(NX, name=f"c_{k}") for k in range(N)],
            "cos": cp.Parameter(N + 1, name="cos_ref"),
            "sin": cp.Parameter(N + 1, name="sin_ref"),
            "along": cp.Parameter(N + 1, name="along_ref"),
            "cross": cp.Parameter(N + 1, name="cross_ref"),
            "v": cp.Parameter(N + 1, name="v_ref"),
            "theta": cp.Parameter(N + 1, name="theta_ref"),
            "lower": cp.Parameter(N + 1, name="corridor_lower"),
            "upper": cp.Parameter(N + 1, name="corridor_upper"),
        }

        # Error in the frame of the path. t = (cos, sin) points along the reference,
        # n = (-sin, cos) points to its left. The reference part of each product is
        # a parameter, so the error is linear in the states.
        along = cp.multiply(p["cos"], X[0, :]) + cp.multiply(p["sin"], X[1, :]) - p["along"]
        cross = -cp.multiply(p["sin"], X[0, :]) + cp.multiply(p["cos"], X[1, :]) - p["cross"]
        error = cp.vstack([along, cross, X[2, :] - p["v"], X[3, :] - p["theta"]])

        # sum_squares(sqrt(Q) e) equals e' Q e. This form keeps the problem inside
        # the DPP rules of CVXPY, so CVXPY compiles the problem only once.
        q = np.diag(np.sqrt(cfg.state_cost))
        qf = np.diag(np.sqrt(cfg.final_state_cost))
        r = np.diag(np.sqrt(cfg.input_cost))
        rd = np.diag(np.sqrt(cfg.input_rate_cost))

        # The input of the last cycle stands before the plan. So the first change
        # u_0 - u_last gets the same cost and the same limit as each later change.
        dU = cp.diff(cp.hstack([cp.reshape(p["u_last"], (NU, 1), order="F"), U]), axis=1)

        cost = cp.sum_squares(q @ error[:, 1:N])
        cost += cp.sum_squares(qf @ error[:, N])
        cost += cp.sum_squares(r @ U)
        cost += cp.sum_squares(rd @ dU)

        constraints = [X[:, 0] == p["x0"]]
        for k in range(N):
            constraints.append(X[:, k + 1] == p["A"][k] @ X[:, k] + p["B"][k] @ U[:, k] + p["c"][k])
        constraints += [
            cp.abs(X[2, 1:]) <= car.max_speed,
            cp.abs(U[0, :]) <= car.max_acc,
            cp.abs(U[1, :]) <= car.max_steer,
            cp.abs(dU[0, :]) <= car.max_d_acc * self.dt,
            cp.abs(dU[1, :]) <= car.max_d_steer * self.dt,
        ]

        # Corridor: lower_k <= cross-track error_k <= upper_k for each step after step 0.
        # A slack s_k >= 0 lets a bound give way, for a price.
        if cfg.slack == "hard":
            slack = None
            lower_bound, upper_bound = p["lower"][1:], p["upper"][1:]
        else:
            slack = cp.Variable(N, nonneg=True, name="slack")  # one for each step 1 to N
            lower_bound, upper_bound = p["lower"][1:] - slack, p["upper"][1:] + slack
            if cfg.slack == "linear":
                cost += cfg.slack_penalty * cp.sum(slack)
            elif cfg.slack == "quadratic":
                cost += cfg.slack_penalty * cp.sum_squares(slack)
            else:
                raise ValueError(f"unknown slack mode: {cfg.slack}")
        self.corridor_constraints = (cross[1:] >= lower_bound, cross[1:] <= upper_bound)
        constraints += list(self.corridor_constraints)

        self._X, self._U, self._slack, self._p = X, U, slack, p
        self.problem = cp.Problem(cp.Minimize(cost), constraints)
        self.build_time = time.perf_counter() - t0

    # ---------------------------------------------------------------- one cycle

    def reset(self):
        """Forgets the last plan, the last input and the state of the solver.

        Call it before a new run. Then the run does not depend on earlier runs.
        """
        self._previous = None
        self._last_input = np.zeros(NU)
        self._fresh = True

    def last_input(self):
        """The input that the last cycle gave to the car."""
        return self._last_input.copy()

    def initial_guess(self, x0, ref):
        """The guess of a cycle.

        First cycle: the car follows the reference with zero inputs.
        Later cycles: the last plan, moved one step forward in time. Then the guess
        turns and moves as one piece until its first pose is the measured pose.
        """
        if self._previous is None:
            return np.array(ref, dtype=float), np.zeros((NU, self.horizon))
        last_x, last_u = self._previous
        u = np.hstack((last_u[:, 1:], last_u[:, -1:]))
        x = np.hstack((last_x[:, 1:], step(last_x[:, -1], last_u[:, -1], self.dt, self.vehicle.wheelbase)[:, None]))
        turn = x0[3] - x[3, 0]
        c, s = np.cos(turn), np.sin(turn)
        px, py = x[0] - x[0, 0], x[1] - x[1, 0]
        x[0], x[1] = x0[0] + c * px - s * py, x0[1] + s * px + c * py
        x[3] += turn
        x[:, 0] = x0
        return x, u

    def linear_models(self, x_guess, u_guess, mode="trajectory"):
        """One (Ad, Bd, cd) for each step.

        "trajectory": step k uses the guess at step k (a time-varying model).
        "current":    each step uses the guess at step 0 (one model for the horizon).
        """
        L = self.vehicle.wheelbase
        if mode == "current":
            model = linearize(x_guess[:, 0], u_guess[:, 0], self.dt, L)
            return [model] * self.horizon
        if mode != "trajectory":
            raise ValueError(f"unknown linearization mode: {mode}")
        return [linearize(x_guess[:, k], u_guess[:, k], self.dt, L) for k in range(self.horizon)]

    def solve(self, x0, ref, obstacle=None, max_iter=1, tolerance=1e-2, mode="trajectory",
              warm_start=True, solver="OSQP", eps=1e-3, guess=None, commit=True):
        """Runs one control cycle and returns a `Plan`.

        x0        measured state [x, y, v, heading]
        ref       reference (4, N+1), rows x, y, v, heading, in the frame of x0
        obstacle  nearest obstacle (x, y, radius, vx, vy) in the same frame, or None
        max_iter  largest number of QPs in this cycle
        tolerance the cycle stops when the states change less than this number
        mode      "trajectory" or "current": where the linear models come from
        warm_start False: do not use the last plan; start from the reference
        guess     optional (states, inputs) to start from, in place of the usual guess
        commit    False: the controller does not remember this plan (for experiments)
        """
        t0 = time.perf_counter()
        x0 = np.asarray(x0, dtype=float)
        ref = np.asarray(ref, dtype=float)
        if ref.shape != (NX, self.horizon + 1):
            raise ValueError(f"the reference must have the shape {(NX, self.horizon + 1)}")
        if not warm_start:
            self._previous = None
        p = self._p
        p["x0"].value = x0
        p["u_last"].value = self._last_input
        c, s = np.cos(ref[3]), np.sin(ref[3])
        p["cos"].value, p["sin"].value = c, s
        p["along"].value = c * ref[0] + s * ref[1]
        p["cross"].value = -s * ref[0] + c * ref[1]
        p["v"].value, p["theta"].value = ref[2], ref[3]
        lower, upper = corridor_bounds(ref, obstacle, self.dt, self.clearance, self.track_inner)
        p["lower"].value, p["upper"].value = lower, upper
        bounds = np.vstack((lower, upper))

        x_guess, u_guess = guess if guess is not None else self.initial_guess(x0, ref)
        changes, status, solver_time = [], "not solved", 0.0
        for _ in range(max_iter):
            for k, (Ad, Bd, cd) in enumerate(self.linear_models(x_guess, u_guess, mode)):
                p["A"][k].value, p["B"][k].value, p["c"][k].value = Ad, Bd, cd
            status = self._solve_qp(solver, eps)
            stats = self.problem.solver_stats
            solver_time += float(stats.solve_time or 0.0) if stats is not None else 0.0
            if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return self._brake(x0, status, len(changes) + 1, changes, t0, bounds, solver_time, commit)
            new_x, new_u = np.array(self._X.value), np.array(self._U.value)
            changes.append(float(np.max(np.abs(new_x - x_guess))))
            x_guess, u_guess = new_x, new_u
            if changes[-1] < tolerance:
                break
        if commit:
            self._previous = (x_guess, u_guess)
            self._last_input = u_guess[:, 0].copy()
        slack = np.zeros(self.horizon + 1)  # step 0 is the measured state: it has no bound
        if self._slack is not None:
            slack[1:] = np.maximum(self._slack.value, 0.0)
        return Plan(x_guess.copy(), u_guess.copy(), True, status, len(changes), changes,
                    time.perf_counter() - t0, solver_time, float(self.problem.value), slack, bounds)

    def _solve_qp(self, solver, eps):
        try:
            if solver == "OSQP":
                # OSQP starts each QP from the solution of the last one. The first QP
                # after a reset starts from zero.
                self.problem.solve(solver=cp.OSQP, enforce_dpp=True, warm_start=not self._fresh,
                                   eps_abs=eps, eps_rel=eps)
                self._fresh = False
            else:
                self.problem.solve(solver=solver, enforce_dpp=True)
        except cp.SolverError:
            return "solver_error"
        return self.problem.status

    def _brake(self, x0, status, iterations, changes, t0, bounds, solver_time, commit):
        """No solution: brake with the largest deceleration. A real car needs more than this."""
        u = np.zeros((NU, self.horizon))
        v = x0[2]
        for k in range(self.horizon):
            a = -self.vehicle.max_acc if v > 0.0 else 0.0
            u[0, k] = a
            v = max(0.0, v + a * self.dt)
        if commit:
            self._previous = None
            self._last_input = u[:, 0].copy()
        return Plan(None, u, False, status, iterations, changes, time.perf_counter() - t0,
                    solver_time, float("nan"), np.zeros(self.horizon + 1), bounds)


def objective(config, states, inputs, ref, u_last):
    """The cost of the QP for given states and inputs, without the slack term. Plain NumPy.

        sum_{k=1}^{N-1} e_k' Q e_k  +  e_N' Qf e_N  +  sum_k u_k' R u_k  +  sum_k du_k' Rd du_k

    e_k is the error in the frame of the path: along-track, cross-track, speed, heading.
    The tests compare this number with the value that CVXPY reports.
    """
    c, s = np.cos(ref[3]), np.sin(ref[3])
    dx, dy = states[0] - ref[0], states[1] - ref[1]
    error = np.vstack((c * dx + s * dy, -s * dx + c * dy, states[2] - ref[2], states[3] - ref[3]))
    du = np.diff(np.hstack((np.asarray(u_last, dtype=float)[:, None], inputs)), axis=1)
    q, qf = np.array(config.state_cost), np.array(config.final_state_cost)
    r, rd = np.array(config.input_cost), np.array(config.input_rate_cost)
    return float((q[:, None] * error[:, 1:-1] ** 2).sum() + (qf * error[:, -1] ** 2).sum()
                 + (r[:, None] * inputs**2).sum() + (rd[:, None] * du**2).sum())
