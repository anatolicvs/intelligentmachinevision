"""Stage 6: the horizon problem of the car, solved the MPCGPU way.

The car and its cost come from the lesson fundamentals/iterative_mpc. That lesson gives the
problem to a QP solver (CVXPY and OSQP). This file solves the same cost and the same linear
models with the three steps of MPCGPU: Schur complement, conjugate gradient, way back.

Two differences to fundamentals/iterative_mpc, on purpose:

    1. No limits. The Schur method of the paper has equality constraints only. Speed, input,
       rate and corridor limits are not in this solve. The loop clips the first input.
    2. A larger state. The cost has a term for the change of the input, u_k - u_{k-1}. It couples
       two neighbor steps, so G is not block diagonal. The fix: the state gets the last input,
       s_k = (x_k, u_{k-1}), and the new input is the change v_k = u_k - u_{k-1}.

With the larger state the cost is again one block for each knot, and the paper formulas hold.
"""

from dataclasses import dataclass, field

import numpy as np

from fundamentals.iterative_mpc.controller import MpcConfig, objective
from fundamentals.iterative_mpc.model import NU, NX, Vehicle, linearize, step
from fundamentals.iterative_mpc.path import reference, tracking_errors

from .lq import LqProblem, unpack
from .pcg import PRECONDITIONERS, pcg
from .schur import recover_step, schur_system

NS = NX + NU  # size of the larger state: car state and last input
ALPHAS = tuple(0.5**p for p in range(8))  # step sizes of the line search: 1, 1/2, ..., 1/128 (paper code)


def error_map(heading):
    """T with e = T (x - x_ref): the error in the frame of the path (along, cross, speed, heading)."""
    c, s = np.cos(heading), np.sin(heading)
    T = np.eye(NX)
    T[0, :2] = c, s
    T[1, :2] = -s, c
    return T


def car_problem(x0, ref, x_guess, u_guess, u_last, config, wheelbase, first_weight=1.0):
    """The LQ problem of one planning cycle, in changes of the guess.

    x0        measured state (4,)
    ref       reference (4, N+1) in the same frame as x0
    x_guess   (4, N+1) and u_guess (2, N): the guess that the linear models use
    u_last    the input of the last cycle (2,)
    first_weight  scale of the cost block of knot 0. The start state is fixed, so this number
                  changes the multipliers and the speed of CG, and it never changes the step.
                  Knot 0 gets the cost of a normal knot. Then the multipliers of the last
                  cycle, moved by one knot, are a good start value (as in the paper code).
    """
    N = u_guess.shape[1]
    q_w, qf_w = np.array(config.state_cost), np.array(config.final_state_cost)
    r_w, rd_w = np.array(config.input_cost), np.array(config.input_rate_cost)
    w_guess = np.hstack((np.asarray(u_last, dtype=float)[:, None], u_guess))  # w_k = u_{k-1}, (2, N+1)
    v_guess = np.diff(w_guess, axis=1)  # v_k = u_k - u_{k-1}, (2, N)

    Q = np.zeros((N + 1, NS, NS))
    q = np.zeros((N + 1, NS))
    for k in range(N + 1):
        T = error_map(ref[3, k])
        scale = first_weight if k == 0 else 1.0
        Q[k, :NX, :NX] = scale * 2.0 * T.T @ np.diag(qf_w if k == N else q_w) @ T
        Q[k, NX:, NX:] = scale * 2.0 * np.diag(r_w)
        q[k, :NX] = Q[k, :NX, :NX] @ (x_guess[:, k] - ref[:, k])
        q[k, NX:] = Q[k, NX:, NX:] @ w_guess[:, k]
    R = np.tile(2.0 * np.diag(rd_w), (N, 1, 1))
    r = (2.0 * rd_w[:, None] * v_guess).T.copy()

    A = np.zeros((N, NS, NS))
    B = np.zeros((N, NS, NU))
    c = np.zeros((N + 1, NS))
    c[0, :NX] = x_guess[:, 0] - x0
    for k in range(N):
        Ad, Bd, _ = linearize(x_guess[:, k], u_guess[:, k], config.dt, wheelbase)
        A[k, :NX, :NX], A[k, :NX, NX:] = Ad, Bd
        A[k, NX:, NX:] = np.eye(NU)
        B[k, :NX], B[k, NX:] = Bd, np.eye(NU)
        c[k + 1, :NX] = x_guess[:, k + 1] - step(x_guess[:, k], u_guess[:, k], config.dt, wheelbase)
    return LqProblem(Q=Q, R=R, q=q, r=r, A=A, B=B, c=c)


def apply_step(problem, x_guess, u_guess, dz, alpha=1.0):
    """The guess plus alpha times the step. Returns (states (4, N+1), inputs (2, N))."""
    ds, _ = unpack(problem, dz)
    return x_guess + alpha * ds[:, :NX].T, u_guess + alpha * ds[1:, NX:].T


def merit(config, x0, x, u, ref, u_last, wheelbase, mu=10.0):
    """Cost plus mu times the sum of the absolute defects of the true model (L1 merit function)."""
    defect = np.abs(x[:, 0] - x0).sum()
    for k in range(u.shape[1]):
        defect += np.abs(x[:, k + 1] - step(x[:, k], u[:, k], config.dt, wheelbase)).sum()
    return objective(config, x, u, ref, u_last) + mu * defect


def line_search(config, x0, problem, x_guess, u_guess, dz, ref, u_last, wheelbase, mu=10.0):
    """Tries each step size and keeps the best one. Returns (alpha, merits (8,), merit of the guess).

    The eight trials do not depend on each other. The paper code runs them at the same time.
    alpha = 0 means: no trial is better than the guess.
    """
    base = merit(config, x0, x_guess, u_guess, ref, u_last, wheelbase, mu)
    merits = np.array([merit(config, x0, *apply_step(problem, x_guess, u_guess, dz, a), ref, u_last, wheelbase, mu)
                       for a in ALPHAS])
    best = int(np.argmin(merits))
    return (ALPHAS[best] if merits[best] < base else 0.0), merits, base


@dataclass
class CarPlan:
    x: np.ndarray  # (4, N+1)
    u: np.ndarray  # (2, N)
    alpha: float  # accepted step size of the last iteration
    iterations: int  # CG iterations of all linear systems of this cycle
    residual: float  # largest |b - M lambda| / |b| of these systems
    multipliers: np.ndarray  # (N+1, 6) lambda, the start value of the next system
    history: list = field(default_factory=list)  # one dict for each linear system of this cycle


class PcgMpc:
    """Path-tracking MPC for the kinematic bicycle with a Schur complement and CG in place of a QP solver."""

    def __init__(self, vehicle=None, config=None, preconditioner="stair", rel_tol=1e-6, abs_tol=0.0, max_iter=2000,
                 sqp_iterations=1):
        self.vehicle = vehicle or Vehicle()
        self.config = config or MpcConfig()
        self.horizon = self.config.horizon
        self.preconditioner = preconditioner
        self.rel_tol = rel_tol
        self.abs_tol = abs_tol
        self.max_iter = max_iter
        self.sqp_iterations = sqp_iterations
        self.reset()

    def reset(self):
        self._previous = None  # (states, inputs, multipliers) of the last plan
        self._last_input = np.zeros(NU)

    def last_input(self):
        return self._last_input.copy()

    def initial_guess(self, x0, ref):
        """First cycle: the reference with zero inputs. Later: the last plan, one step later.

        Returns (states, inputs, multipliers or None).
        """
        if self._previous is None:
            return np.array(ref, dtype=float), np.zeros((NU, self.horizon)), None
        last_x, last_u, last_lam = self._previous
        u = np.hstack((last_u[:, 1:], last_u[:, -1:]))
        tail = step(last_x[:, -1], last_u[:, -1], self.config.dt, self.vehicle.wheelbase)
        x = np.hstack((last_x[:, 1:], tail[:, None]))
        x[:, 0] = x0
        lam = np.vstack((last_lam[1:], last_lam[-1:]))
        return x, u, lam

    def solve(self, x0, ref, warm_start=True, guess=None, commit=True, search=True, observer=None):
        """One planning cycle: `sqp_iterations` times one linear system and one line search.

        observer  a function (problem, start value) -> dict. The cycle calls it for each linear system
                  and keeps the dict in the history. The experiments use it to count iterations.
        """
        x0 = np.asarray(x0, dtype=float)
        if guess is not None:
            x_guess, u_guess, lam0 = (*guess, None)[:3]
        else:
            x_guess, u_guess, lam0 = self.initial_guess(x0, ref)
        L, history, alpha = self.vehicle.wheelbase, [], 1.0
        for _ in range(self.sqp_iterations):
            problem = car_problem(x0, ref, x_guess, u_guess, self._last_input, self.config, L)
            system = schur_system(problem)
            start = lam0 if warm_start else None
            result = pcg(system.matrix, system.rhs, PRECONDITIONERS[self.preconditioner](system.matrix), x0=start,
                         rel_tol=self.rel_tol, abs_tol=self.abs_tol, max_iter=self.max_iter, stop="residual")
            dz = recover_step(problem, system, result.x)
            alpha = 1.0
            if search:
                alpha, _, _ = line_search(self.config, x0, problem, x_guess, u_guess, dz, ref, self._last_input, L)
            rhs_norm = float(np.linalg.norm(system.rhs))
            record = {"iterations": result.iterations, "alpha": alpha, "rhs_norm": rhs_norm,
                      "residual": float(np.linalg.norm(system.rhs - system.matrix.matvec(result.x))) / max(rhs_norm, 1e-300),
                      "step_size": float(np.abs(dz).max())}
            if observer is not None:
                record.update(observer(problem, lam0))
            history.append(record)
            lam0 = result.x
            if alpha == 0.0:  # no trial is better than the guess: keep the guess
                break
            x_guess, u_guess = apply_step(problem, x_guess, u_guess, dz, alpha)
        plan = CarPlan(x_guess, u_guess, alpha, sum(h["iterations"] for h in history),
                       max(h["residual"] for h in history), lam0, history)
        if commit:
            self._previous = (plan.x, plan.u, plan.multipliers)
            self._last_input = self.clip(plan.u[:, 0])
        return plan

    def clip(self, u):
        """The limits of the actuators. The plan does not know them."""
        car = self.vehicle
        return np.array([np.clip(u[0], -car.max_acc, car.max_acc), np.clip(u[1], -car.max_steer, car.max_steer)])


def count_iterations(problem, lam_warm, rel_tol=1e-6, abs_tol=0.0, max_iter=5000):
    """CG iterations for one system: each preconditioner, cold start (zero) and warm start.

    The dict also holds the relative residual of the warm start value before the first iteration.
    """
    system = schur_system(problem)
    rhs_norm = float(np.linalg.norm(system.rhs))
    counts = {}
    if lam_warm is not None:
        counts["warm_residual"] = float(np.linalg.norm(system.rhs - system.matrix.matvec(lam_warm))) / rhs_norm
    for name, make in PRECONDITIONERS.items():
        P = make(system.matrix)
        for start, x0 in (("cold", None), ("warm", lam_warm)):
            if start == "warm" and lam_warm is None:
                continue
            counts[f"{name}_{start}"] = pcg(system.matrix, system.rhs, P, x0=x0, rel_tol=rel_tol, abs_tol=abs_tol,
                                            max_iter=max_iter, stop="residual").iterations
    return counts


def run_lap(mpc, track, start, target_speed, max_time=80.0, goal_threshold=0.2, count=False, clip=True):
    """Drives the bicycle model along the track in the world frame. Returns a dict of arrays.

    count  True: each linear system is also solved with each preconditioner, cold and warm.
    clip   True: the car gets the first input inside the actuator limits.
    """
    mpc.reset()
    cfg, L = mpc.config, mpc.vehicle.wheelbase
    state = np.array(start, dtype=float)
    log = {k: [] for k in ("cte", "heading", "iterations", "residual", "alpha", "over_limit", "u")}
    systems, states = [], [state.copy()]
    s_hint, reached, t = None, False, 0.0
    observer = (lambda problem, lam: count_iterations(problem, lam, mpc.rel_tol, mpc.abs_tol)) if count else None
    while t < max_time - 1e-9:
        if np.hypot(*(state[:2] - track.end)) < goal_threshold:
            reached = True
            break
        ref, s_hint = reference(track, state, target_speed, mpc.horizon, cfg.dt, s_hint)
        plan = mpc.solve(state, ref, observer=observer)
        systems.append(plan.history)
        raw = plan.u[:, 0]
        u = mpc.clip(raw) if clip else raw
        state = step(state, u, cfg.dt, L)
        cte, heading_error = tracking_errors(track, state, s_hint)
        for key, value in zip(log, (cte, heading_error, plan.iterations, plan.residual, plan.alpha,
                                    bool(np.any(np.abs(raw - mpc.clip(raw)) > 1e-9)), u)):
            log[key].append(value)
        states.append(state.copy())
        t += cfg.dt
    out = {k: np.array(v) for k, v in log.items()}
    out.update(states=np.array(states).T, reached=reached, time_s=len(log["cte"]) * cfg.dt, systems=systems)
    return out


def lap_summary(run):
    """The numbers of one lap for the result tables."""
    first = [cycle[0] for cycle in run["systems"]]
    later = [record for cycle in run["systems"] for record in cycle[1:]]
    summary = {
        "reached": bool(run["reached"]), "time_s": float(run["time_s"]), "cycles": int(len(run["cte"])),
        "linear_systems": int(sum(len(cycle) for cycle in run["systems"])),
        "cte_rmse_m": float(np.sqrt(np.mean(run["cte"] ** 2))), "cte_max_m": float(np.abs(run["cte"]).max()),
        "heading_rmse_deg": float(np.degrees(np.sqrt(np.mean(run["heading"] ** 2)))),
        "cg_iterations_per_cycle_mean": float(np.mean(run["iterations"])),
        "cg_iterations_per_cycle_max": int(np.max(run["iterations"])),
        "full_step_share": float(np.mean([record["alpha"] == 1.0 for cycle in run["systems"] for record in cycle])),
        "rejected_steps": int(sum(record["alpha"] == 0.0 for cycle in run["systems"] for record in cycle)),
        "first_input_over_limit_share": float(np.mean(run["over_limit"])),
    }
    for label, records in (("first_system_of_cycle", first), ("later_systems_of_cycle", later)):
        keys = sorted({key for record in records for key in record if key.endswith(("_cold", "_warm"))})
        if keys:
            summary[label] = {key: {"mean": float(np.mean([r[key] for r in records if key in r])),
                                    "max": int(np.max([r[key] for r in records if key in r]))} for key in keys}
            residuals = [r["warm_residual"] for r in records if "warm_residual" in r]
            summary[label]["warm_start_residual_median"] = float(np.median(residuals)) if residuals else None
    return summary
