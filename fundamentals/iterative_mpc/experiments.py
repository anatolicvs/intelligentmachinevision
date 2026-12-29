"""The measurements of the lesson. Each number in README.md comes from this file.

Run from the repository root:

    pixi run --frozen -e pora python -m fundamentals.iterative_mpc.experiments

Output: figures/iterative_mpc_results.json and the figures 01 to 08.
The MuJoCo images need MUJOCO_GL=egl and a GPU. Without them, add --no-render.
The times in milliseconds depend on the machine. Each other number repeats exactly
on the same machine and the same library versions.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path as FilePath

import numpy as np

from . import mujoco_car, scene, viz
from .controller import IterativeMpc, MpcConfig, objective
from .model import Vehicle, jacobians, jacobians_numeric, linearize, predict_linear, rollout, step
from .path import ego_to_world, reference, sample, spline_path, to_ego
from .simulate import plan_gap, run_kinematic

FIGURES = FilePath(__file__).resolve().parent / "figures"
RESULTS = FIGURES / "iterative_mpc_results.json"
MUJOCO_CONFIG = mujoco_car.UPSTREAM_MUJOCO_CONFIG
VARIANTS = {
    "one model from the current state": dict(mode="current"),
    "cold start, 1 QP": dict(warm_start=False),
    "real-time iteration (warm start, 1 QP)": dict(),
    "warm start, at most 3 QPs": dict(max_iter=3),
    "warm start, until converged": dict(max_iter=10, tolerance=1e-3),
}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    return plt


def _track():
    return spline_path(scene.WAYPOINTS_X, scene.WAYPOINTS_Y, scene.PATH_STEP)


def _slalom():
    return spline_path(*scene.slalom_waypoints(), scene.PATH_STEP)


# ----------------------------------------------------------------------------- E1


def e1_model():
    """The model, its step size, and the size of the car against the track."""
    from scipy.integrate import solve_ivp

    car, dt = Vehicle(), 0.2
    L = car.wheelbase
    x0, u = np.array([0.0, 0.0, 1.0, 0.0]), np.array([0.0, 0.3])
    f = lambda t, x: [x[2] * np.cos(x[3]), x[2] * np.sin(x[3]), u[0], x[2] * np.tan(u[1]) / L]
    exact_step = solve_ivp(f, (0.0, dt), x0, rtol=1e-11, atol=1e-12).y[:, -1]
    exact_5s = solve_ivp(f, (0.0, 5.0), x0, rtol=1e-11, atol=1e-12).y[:, -1]
    euler_5s = rollout(x0, np.tile(u[:, None], (1, 25)), dt, L)[:, -1]
    fine_5s = rollout(x0, np.tile(u[:, None], (1, 2500)), dt / 100, L)[:, -1]
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        xb = np.array([rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-1.5, 1.5), rng.uniform(-np.pi, np.pi)])
        ub = np.array([rng.uniform(-1, 1), rng.uniform(-0.38, 0.38)])
        (A, B), (An, Bn) = jacobians(xb, ub, L), jacobians_numeric(xb, ub, L)
        worst = max(worst, np.abs(A - An).max(), np.abs(B - Bn).max())
    track, slalom = _track(), _slalom()
    return {
        "wheelbase_m": L,
        "min_turn_radius_m": car.min_turn_radius,
        "max_curvature_per_m": 1.0 / car.min_turn_radius,
        "track_length_m": track.length,
        "track_points": int(track.xy.shape[1]),
        "track_max_curvature_per_m": float(np.abs(track.curvature).max()),
        "slalom_length_m": slalom.length,
        "slalom_max_curvature_per_m": float(np.abs(slalom.curvature).max()),
        "euler_error_one_step_mm": float(np.hypot(*(step(x0, u, dt, L)[:2] - exact_step[:2])) * 1e3),
        "euler_error_5s_m": float(np.hypot(*(euler_5s[:2] - exact_5s[:2]))),
        "euler_error_5s_step_2ms_m": float(np.hypot(*(fine_5s[:2] - exact_5s[:2]))),
        "jacobian_max_difference_200_points": float(worst),
    }


# ----------------------------------------------------------------------------- E2


def e2_linearization(plt):
    """How wrong a linear model is, away from the point where we made it."""
    car, dt, N = Vehicle(), 0.2, 25
    L = car.wheelbase
    x_bar, u_bar = np.array([0.0, 0.0, 1.0, 0.0]), np.zeros(2)
    Ad, Bd, cd = linearize(x_bar, u_bar, dt, L)
    one_step = {}
    for deg in (5, 10, 20, 40, 80):
        x = x_bar + np.array([0.0, 0.0, 0.0, np.radians(deg)])
        error = np.hypot(*((Ad @ x + Bd @ u_bar + cd)[:2] - step(x, u_bar, dt, L)[:2]))
        one_step[str(deg)] = float(error * 1e3)

    x0 = np.array([0.0, 0.0, 1.0, 0.0])
    inputs = np.tile(np.array([[0.0], [0.25]]), (1, N))
    truth = rollout(x0, inputs, dt, L)
    straight = rollout(x0, np.zeros((2, N)), dt, L)
    models = {
        "one model from the start state": [linearize(x0, inputs[:, 0], dt, L)] * N,
        "one model for each step, around a straight guess": [linearize(straight[:, k], np.zeros(2), dt, L) for k in range(N)],
        "one model for each step, around the true motion": [linearize(truth[:, k], inputs[:, k], dt, L) for k in range(N)],
    }
    predictions = {name: predict_linear(x0, inputs, m) for name, m in models.items()}
    end_error = {name: float(np.hypot(*(p[:2, -1] - truth[:2, -1]))) for name, p in predictions.items()}
    worst_error = {name: float(np.max(np.hypot(*(p[:2] - truth[:2])))) for name, p in predictions.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    degs = np.array([int(k) for k in one_step])
    ax1.loglog(degs, list(one_step.values()), "o-", color=viz.COLORS["trail"], label="measured")
    ax1.loglog(degs, 1e3 * dt * 1.0 * np.radians(degs) ** 2 / 2, "--", color="k", lw=0.8,
               label=r"$\frac{1}{2}\,dt\,v\,\Delta\theta^2$")
    ax1.set_xlabel("heading away from the linearization point (deg)")
    ax1.set_ylabel("position error of one step (mm)")
    ax1.set_title("One step: the error grows with the square of the distance")
    ax1.legend()
    ax2.plot(truth[0], truth[1], "k-", lw=2.2, label="true motion (nonlinear model)")
    styles = [("#d64545", "--"), (viz.COLORS["corridor"], "-."), (viz.COLORS["plan"], ":")]
    for (name, p), (color, ls) in zip(predictions.items(), styles):
        ax2.plot(p[0], p[1], ls, color=color, lw=1.8, label=f"{name}: end error {end_error[name]:.2f} m")
    ax2.set_aspect("equal")
    ax2.set_xlim(-2.2, 5.6)
    ax2.set_ylim(-1.2, 5.2)
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    ax2.set_title("5 s with a steering angle of 0.25 rad")
    ax2.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "01_linearization.png")
    plt.close(fig)
    return {"one_step_error_mm_by_heading_deg": one_step, "horizon_end_error_m": end_error,
            "horizon_worst_error_m": worst_error, "horizon_steps": N, "steer_rad": 0.25, "speed_m_s": 1.0}


# ----------------------------------------------------------------------------- E3


def e3_iterations(plt):
    """One control cycle from a cold start: what each further QP adds."""
    track, mpc = _track(), IterativeMpc()
    i = int(np.argmax(np.abs(track.curvature)))
    s_start = track.s[i] - 1.0
    x, y, heading = sample(track, s_start)
    normal = np.array([-np.sin(heading), np.cos(heading)])
    state = np.array([x + 0.3 * normal[0], y + 0.3 * normal[1], 1.0, heading + np.radians(25.0)])
    ref_world, _ = reference(track, state, 1.0, mpc.horizon, mpc.dt)
    ref = to_ego(state, ref_world)
    x0 = np.array([0.0, 0.0, state[2], 0.0])
    rows, plans, guess = [], [], None
    for k in range(1, 9):
        plan = mpc.solve(x0, ref, guess=guess, commit=False, eps=1e-6)
        true_states = rollout(x0, plan.u, mpc.dt, mpc.vehicle.wheelbase)
        rows.append({
            "qp": k,
            "change_m": plan.changes[0],
            "plan_gap_m": plan_gap(mpc, x0, plan),
            "cost_qp": plan.cost,
            "cost_true": objective(mpc.config, true_states, plan.u, ref, np.zeros(2)),
        })
        plans.append((plan.x.copy(), true_states))
        guess = (plan.x, plan.u)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ref_xy = ego_to_world(state, ref[:2])
    ax1.plot(track.xy[0], track.xy[1], color=viz.COLORS["path"], lw=1.2, label="path")
    ax1.plot(ref_xy[0], ref_xy[1], "o", color=viz.COLORS["path"], ms=3, label="reference of this cycle")
    for k, color in ((0, "#d64545"), (1, viz.COLORS["corridor"]), (3, viz.COLORS["plan"])):
        plan_xy, true_xy = ego_to_world(state, plans[k][0][:2]), ego_to_world(state, plans[k][1][:2])
        ax1.plot(plan_xy[0], plan_xy[1], "-", color=color, lw=1.6, label=f"QP {k + 1}: what the QP expects")
        ax1.plot(true_xy[0], true_xy[1], ":", color=color, lw=1.6, label=f"QP {k + 1}: what the car would do")
    ax1.plot(state[0], state[1], "ks", ms=6, label="car")
    ax1.set_aspect("equal")
    pad = 1.0
    ax1.set_xlim(min(ref_xy[0].min(), state[0]) - pad, max(ref_xy[0].max(), state[0]) + pad)
    ax1.set_ylim(min(ref_xy[1].min(), state[1]) - pad, max(ref_xy[1].max(), state[1]) + pad)
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_title("One cycle, cold start: expectation against truth")
    ax1.legend(fontsize=6.5, loc="best")
    n = [r["qp"] for r in rows]
    ax2.semilogy(n, [r["plan_gap_m"] for r in rows], "o-", color=viz.COLORS["trail"], label="plan gap (m)")
    ax2.semilogy(n, [r["change_m"] for r in rows], "s--", color=viz.COLORS["path"], label="change against the guess (m)")
    ax2.axhline(1e-2, color="k", lw=0.7, ls=":")
    ax2.text(8.0, 1.25e-2, "default tolerance 0.01", ha="right", fontsize=7)
    ax2.set_xlabel("number of QPs in the cycle")
    ax2.set_title("Each QP makes the linear models more true")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "02_iterations.png")
    plt.close(fig)
    return {"start_offset_m": 0.3, "start_heading_error_deg": 25.0, "speed_m_s": 1.0, "rows": rows}


# ----------------------------------------------------------------------------- E4


def e4_closed_loop(plt):
    """Full runs on the model itself, with five ways to choose the linear models."""
    mpc = IterativeMpc()
    cases = {
        "track, 1.0 m/s": dict(track=_track(), start=scene.START, target_speed=1.0),
        "slalom, 1.4 m/s": dict(track=_slalom(), start=(0.0, 0.0, 0.0, 0.0), target_speed=1.4),
    }
    out, runs = {}, {}
    for case, kw in cases.items():
        out[case] = {}
        for name, options in VARIANTS.items():
            run = run_kinematic(mpc, **kw, **options)
            out[case][name] = run.summary()
            runs[(case, name)] = run

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    colors = ["#d64545", viz.COLORS["corridor"], viz.COLORS["trail"], viz.COLORS["plan"], "k"]
    for row, (case, kw) in enumerate(cases.items()):
        ax = axes[row, 0]
        viz.draw_map(ax, kw["track"], mpc.track_inner)
        for (name, _), color in zip(VARIANTS.items(), colors):
            if name in ("one model from the current state", "real-time iteration (warm start, 1 QP)"):
                r = runs[(case, name)]
                ax.plot(r.states[0], r.states[1], color=color, lw=1.3, label=name)
        ax.set_title(f"{case}: driven paths")
        ax.legend(fontsize=6.5, loc="best")
        ax = axes[row, 1]
        for (name, _), color in zip(VARIANTS.items(), colors):
            r = runs[(case, name)]
            ax.semilogy(r.t, np.maximum(r.gap, 1e-7), color=color, lw=1.0, label=name)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("plan gap (m)")
        ax.set_title(f"{case}: how far each plan is from the truth")
        ax.legend(fontsize=6.5, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "03_closed_loop.png")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- E5


def _upstream_timing(x0, ref):
    """The time of one cycle of the upstream controller on the same problem, or None without the submodule."""
    root = mujoco_car.REPO_ROOT / "third_party" / "mpc_python" / "mpc_python"
    if not (root / "cvxpy_mpc" / "cvxpy_mpc.py").exists():
        return None
    sys.path.insert(0, str(root))
    try:
        from cvxpy_mpc import MPC
    except ImportError:
        return None
    finally:
        sys.path.remove(str(root))
    theirs = MPC("config/mpc.yaml")
    t0 = time.perf_counter()
    theirs.solve(x0, ref)
    first = time.perf_counter() - t0
    cycle, solver = [], []
    for _ in range(50):
        t0 = time.perf_counter()
        theirs.solve(x0, ref)
        cycle.append(time.perf_counter() - t0)
        solver.append(theirs._problem.solver_stats.solve_time)
    problem = theirs._problem
    return {
        "first_solve_ms": first * 1e3,
        "later_solve_ms_median": float(np.median(cycle) * 1e3),
        "later_solve_solver_part_ms_median": float(np.median(solver) * 1e3),
        "variables": int(sum(v.size for v in problem.variables())),
        "parameters": int(sum(p.size for p in problem.parameters())),
        "constraints": int(sum(c.size for c in problem.constraints)),
    }


def e5_build_once():
    """What the CVXPY parameters save: the time of one cycle in three setups."""
    track = _track()
    state = np.array(scene.START)
    first = IterativeMpc()
    ref_world, _ = reference(track, state, 1.0, first.horizon, first.dt)
    ref, x0 = to_ego(state, ref_world), np.array([0.0, 0.0, 0.0, 0.0])
    t0 = time.perf_counter()
    first.solve(x0, ref)
    first_solve = time.perf_counter() - t0
    again, solver = [], []
    for _ in range(50):
        plan = first.solve(x0, ref, commit=False)
        again.append(plan.solve_time)
        solver.append(plan.solver_time)
    rebuild = []
    for _ in range(8):
        t0 = time.perf_counter()
        IterativeMpc().solve(x0, ref)
        rebuild.append(time.perf_counter() - t0)
    problem = first.problem
    return {
        "expression_build_ms": first.build_time * 1e3,
        "first_solve_ms": first_solve * 1e3,
        "later_solve_ms_median": float(np.median(again) * 1e3),
        "later_solve_solver_part_ms_median": float(np.median(solver) * 1e3),
        "rebuild_each_cycle_ms_median": float(np.median(rebuild) * 1e3),
        "is_dpp": bool(problem.is_dcp(dpp=True)),
        "variables": int(sum(v.size for v in problem.variables())),
        "parameters": int(sum(p.size for p in problem.parameters())),
        "constraints": int(sum(c.size for c in problem.constraints)),
        "control_period_ms": first.dt * 1e3,
        "upstream": _upstream_timing(x0, ref),
    }


# ----------------------------------------------------------------------------- E6


def e6_corridor(plt):
    """Obstacles as a corridor, and what the slack does."""
    track, mpc = _track(), IterativeMpc()
    static = tuple(dict(o, speed=0.0) for o in scene.OBSTACLES)
    laps = {
        "no obstacles": dict(),
        "static obstacles": dict(obstacles=static),
        "moving obstacles": dict(obstacles=scene.OBSTACLES),
        "moving obstacles, one model from the current state": dict(obstacles=scene.OBSTACLES, mode="current"),
    }
    out = {"laps": {}}
    runs = {}
    for name, kw in laps.items():
        runs[name] = run_kinematic(mpc, track, keep_plans=True, **kw)
        out["laps"][name] = runs[name].summary()
    # The same obstacles, but the controller does not get them: the car drives through them.
    blind = run_kinematic(mpc, track)
    gaps = [min(np.hypot(o[0] - blind.states[0, k + 1], o[1] - blind.states[1, k + 1]) - o[2] - mpc.vehicle.width / 2
                for o in scene.obstacle_states(scene.OBSTACLES, track, (k + 1) * mpc.dt))
            for k in range(len(blind.t))]
    out["laps"]["moving obstacles, controller does not see them"] = dict(blind.summary(), min_clearance_m=float(min(gaps)))

    # One cycle with an obstacle beside the path: hard bound, linear slack, quadratic slack.
    x0 = np.array([0.0, 0.0, 1.0, 0.0])
    N, dt = mpc.horizon, mpc.dt
    ref = np.vstack((np.arange(N + 1) * dt * 1.0, np.zeros(N + 1), np.ones(N + 1), np.zeros(N + 1)))
    obstacle = (2.5, -0.25, 0.3, 0.0, 0.0)
    hard = IterativeMpc(config=MpcConfig(slack="hard"))
    plan_hard = hard.solve(x0, ref, obstacle=obstacle, solver="CLARABEL", max_iter=10, tolerance=1e-6)
    hard.solve(x0, ref, obstacle=obstacle, solver="CLARABEL", guess=(plan_hard.x, plan_hard.u), commit=False)
    duals = np.concatenate([np.atleast_1d(c.dual_value) for c in hard.corridor_constraints])
    lam = float(np.max(np.abs(duals)))
    penalty = {"multiplier_of_hard_problem": lam, "rows": []}
    for factor in (0.1, 0.5, 0.9, 1.1, 2.0, 10.0):
        row = {"penalty_over_multiplier": factor, "penalty": factor * lam}
        for kind in ("linear", "quadratic"):
            soft = IterativeMpc(config=MpcConfig(slack=kind, slack_penalty=factor * lam))
            plan = soft.solve(x0, ref, obstacle=obstacle, solver="CLARABEL", guess=(plan_hard.x, plan_hard.u), commit=False)
            row[f"{kind}_violation_mm"] = float(np.max(plan.slack) * 1e3)
        penalty["rows"].append(row)
    default = IterativeMpc().solve(x0, ref, obstacle=obstacle, solver="CLARABEL", guess=(plan_hard.x, plan_hard.u), commit=False)
    penalty["default_penalty"] = MpcConfig().slack_penalty
    penalty["default_penalty_violation_mm"] = float(np.max(default.slack) * 1e3)
    out["exact_penalty"] = penalty

    # An obstacle that fills the lane: no plan can keep the bounds.
    blocker = (2.5, 0.0, 0.5, 0.0, 0.0)
    plan_blocked_hard = IterativeMpc(config=MpcConfig(slack="hard")).solve(x0, ref, obstacle=blocker)
    plan_blocked_soft = IterativeMpc().solve(x0, ref, obstacle=blocker)
    out["blocked_lane"] = {
        "corridor_lower_m": float(plan_blocked_soft.bounds[0].max()),
        "corridor_upper_m": float(plan_blocked_soft.bounds[1].min()),
        "hard_status": plan_blocked_hard.status, "hard_ok": bool(plan_blocked_hard.ok),
        "hard_first_input": [float(v) for v in plan_blocked_hard.u[:, 0]],
        "soft_status": plan_blocked_soft.status, "soft_ok": bool(plan_blocked_soft.ok),
        "soft_violation_m": float(np.max(plan_blocked_soft.slack)),
    }

    # Figure 04: one moment of the run with moving obstacles, drawn like the upstream dashboard.
    run = runs["moving obstacles"]
    k = max(int(np.argmin(run.clearance)) - 4, 0)
    fig = plt.figure(figsize=(11, 5.2))
    grid = plt.GridSpec(3, 3, figure=fig)
    ax = fig.add_subplot(grid[:, :2])
    viz.draw_map(ax, track, mpc.track_inner, scene.obstacle_states(scene.OBSTACLES, track, run.t[k]),
                 run.states[:, : k + 1], run.plans[k], run.corridors[k], run.states[:, k],
                 (scene.SENSOR_RANGE, scene.SENSOR_FOV_DEG))
    cx, cy = run.states[0, k], run.states[1, k]
    ax.set_xlim(cx - 3.2, cx + 4.8)
    ax.set_ylim(cy - 3.0, cy + 3.0)
    ax.set_title(f"t = {run.t[k]:.1f} s: the plan stays inside the corridor")
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    for row, (values, label, limit) in enumerate((
            (run.inputs[0], "a (m/s$^2$)", mpc.vehicle.max_acc),
            (np.degrees(run.inputs[1]), "steering (deg)", np.degrees(mpc.vehicle.max_steer)),
            (run.states[2, 1:], "v (m/s)", mpc.vehicle.max_speed))):
        axs = fig.add_subplot(grid[row, 2])
        axs.plot(run.t, values, color=viz.COLORS["trail"], lw=1.0)
        axs.axvline(run.t[k], color="k", lw=0.6)
        for sign in (1, -1):
            axs.axhline(sign * limit, color="gray", ls="--", lw=0.8)
        axs.set_ylabel(label)
    axs.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(FIGURES / "04_corridor.png")
    plt.close(fig)

    # Figure 05: violation against the penalty.
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    f = [r["penalty_over_multiplier"] for r in penalty["rows"]]
    ax.loglog(f, [max(r["linear_violation_mm"], 1e-4) for r in penalty["rows"]], "o-", color=viz.COLORS["trail"],
              label=r"linear price $\rho\,s$")
    ax.loglog(f, [max(r["quadratic_violation_mm"], 1e-4) for r in penalty["rows"]], "s--", color=viz.COLORS["path"],
              label=r"quadratic price $\rho\,s^2$")
    ax.axvline(1.0, color="k", lw=0.7, ls=":")
    ax.set_xlabel(r"price $\rho$ / largest multiplier of the hard problem")
    ax.set_ylabel("largest corridor violation (mm)")
    ax.set_title("A linear price is exact above the multiplier")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "05_exact_penalty.png")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- E7


def e7_mujoco(plt, render=True):
    """The same controller with the MuJoCo car as the plant."""
    if not mujoco_car.available():
        return {"skipped": "the submodule third_party/mpc_python is not present"}
    track = _track()
    mpc = IterativeMpc(config=MpcConfig(**MUJOCO_CONFIG))
    out = {"config": {k: list(v) if isinstance(v, tuple) else v for k, v in MUJOCO_CONFIG.items()},
           "open_loop": [mujoco_car.open_loop_response(steer=s) for s in (0.1, 0.2, 0.38)]}

    def lap(**kw):
        run = mujoco_car.run_mujoco(mpc, track, **kw)
        s = run.summary()
        s.update({
            "cte_body_rmse_m": float(np.sqrt(np.mean(run.extra["cte_body"] ** 2))),
            "cte_rear_rmse_m": float(np.sqrt(np.mean(run.extra["cte_rear"] ** 2))),
            "speed_max_m_s": float(run.states[2].max()),
            "drive_force_max_n": float(run.extra["drive_force"].max()),
            "one_step_error_median_mm": float(np.median(run.extra["one_step"]) * 1e3),
        })
        return run, s

    runs = {}
    out["kinematic_plant"] = run_kinematic(mpc, track).summary()
    runs["body"], out["track_body_origin"] = lap(point="body")
    runs["rear"], out["track_rear_axle"] = lap(point="rear")
    out["delay"] = []
    for delay in (0.0, 0.04, 0.10, 0.18):
        row = {"delay_s": delay}
        for compensate in (True, False):
            _, s = lap(point="rear", delay=delay, compensate=compensate)
            key = "compensated" if compensate else "not_compensated"
            row[key] = {k: s[k] for k in ("reached", "time_s", "cte_rmse_m", "cte_max_m", "heading_rmse_deg")}
        out["delay"].append(row)
    out["speed_hold"] = {}
    for hold in ("ramp", "step"):
        _, s = lap(point="rear", speed_hold=hold)
        out["speed_hold"][hold] = {k: s[k] for k in ("cte_rmse_m", "heading_rmse_deg", "speed_max_m_s", "drive_force_max_n")}
    recorder = viz.Recorder(every=1) if render else None
    runs["obstacles"], out["moving_obstacles_rear_axle"] = lap(point="rear", obstacles=scene.OBSTACLES, recorder=recorder)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    viz.draw_map(ax1, track, mpc.track_inner)
    ax1.plot(runs["body"].states[0], runs["body"].states[1], color="#d64545", lw=1.2, label="controller tracks the body origin")
    ax1.plot(runs["rear"].states[0], runs["rear"].states[1], color=viz.COLORS["trail"], lw=1.2, label="controller tracks the rear axle")
    ax1.set_title("MuJoCo car: driven paths")
    ax1.legend(fontsize=7, loc="lower left")
    ax2.plot(runs["body"].t, runs["body"].cte, color="#d64545", lw=1.0, label="body origin")
    ax2.plot(runs["rear"].t, runs["rear"].cte, color=viz.COLORS["trail"], lw=1.0, label="rear axle")
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("cross-track error of the tracked point (m)")
    ax2.set_title("Which point of the car follows the path")
    ax2.legend(fontsize=7)
    delays = [r["delay_s"] * 1e3 for r in out["delay"]]
    ax3.plot(delays, [r["compensated"]["heading_rmse_deg"] for r in out["delay"]], "o-", color=viz.COLORS["plan"], label="with compensation")
    ax3.plot(delays, [r["not_compensated"]["heading_rmse_deg"] for r in out["delay"]], "s--", color="#d64545", label="without")
    ax3.set_xlabel("delay between measurement and input (ms)")
    ax3.set_ylabel("heading error RMS (deg)")
    ax3.set_title("Plan from where the car will be")
    ax3.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_mujoco.png")
    plt.close(fig)

    if recorder is not None and recorder.frames:
        from PIL import Image

        run = runs["obstacles"]
        k0 = max(int(np.argmin(run.clearance)) - 12, 0)
        index = [min(k0 + 4 * i, len(recorder.frames) - 1) for i in range(6)]
        Image.fromarray(np.hstack([recorder.frames[i] for i in index])).save(FIGURES / "07_mujoco_strip.png", optimize=True)
        out["strip_times_s"] = [float(recorder.times[i]) for i in index]
        clip = viz.Recorder()
        clip.frames = [f[::2, ::2] for f in recorder.frames[max(k0 - 10, 0): k0 + 50]]
        clip.save_gif(FIGURES / "08_mujoco_obstacle.gif", fps=10, colors=48)
        out["gif"] = {"frames": len(clip.frames), "sim_seconds": len(clip.frames) * mpc.dt, "playback_speed": 2.0}
    return out


# ----------------------------------------------------------------------------- E8


def e8_frames():
    """The same run in three frames: the ego frame, the world frame, and a compass heading."""
    track, mpc = _track(), IterativeMpc()
    out = {}
    for name, kw in (("ego frame", dict(frame="ego")),
                     ("ego frame, heading from a compass", dict(frame="ego", wrap_heading=True)),
                     ("world frame", dict(frame="world")),
                     ("world frame, heading from a compass", dict(frame="world", wrap_heading=True))):
        run = run_kinematic(mpc, track, **kw)
        out[name] = run.summary()
        out[name]["heading_error_max_deg"] = float(np.degrees(np.max(np.abs(run.heading_error))))
    heading = track.heading
    out["path_heading_min_deg"] = float(np.degrees(heading.min()))
    out["path_heading_max_deg"] = float(np.degrees(heading.max()))
    crossing = np.where(np.diff(np.sign(heading + np.pi)) != 0)[0]
    out["path_distance_where_heading_passes_minus_180_m"] = [float(track.s[i]) for i in crossing]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-render", action="store_true", help="skip the MuJoCo camera images")
    parser.add_argument("--host", default="local", help="label of the machine in the results file")
    parser.add_argument("--only", nargs="*", help="run only these experiments, for example: E2 E3")
    parser.add_argument("--out", help="write the results file and the figures into this folder")
    args = parser.parse_args()
    global FIGURES, RESULTS
    if args.out:
        FIGURES = FilePath(args.out)
        RESULTS = FIGURES / "iterative_mpc_results.json"
    import cvxpy
    import scipy

    FIGURES.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    t0 = time.time()
    experiments = {
        "E1_model": e1_model,
        "E2_linearization": lambda: e2_linearization(plt),
        "E3_iterations": lambda: e3_iterations(plt),
        "E4_closed_loop": lambda: e4_closed_loop(plt),
        "E5_build_once": e5_build_once,
        "E6_corridor": lambda: e6_corridor(plt),
        "E7_mujoco": lambda: e7_mujoco(plt, render=not args.no_render),
        "E8_frames": e8_frames,
    }
    results = json.loads(RESULTS.read_text()) if (args.only and RESULTS.exists()) else {}
    for name, run in experiments.items():
        if args.only and name.split("_")[0] not in args.only:
            continue
        start = time.time()
        results[name] = run()
        print(f"[experiments] {name} done in {time.time() - start:.1f} s", flush=True)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "cvxpy": cvxpy.__version__}
    try:
        import mujoco
        import osqp

        versions.update({"osqp": osqp.__version__, "mujoco": mujoco.__version__})
    except ImportError:
        pass
    cpu = "unknown"
    cpuinfo = FilePath("/proc/cpuinfo")
    if cpuinfo.exists():
        names = [line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith("model name")]
        cpu = names[0] if names else cpu
    results["meta"] = {
        "host": args.host, "cpu": cpu, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_seconds": round(time.time() - t0, 1),
        "upstream": "mcarfagno/mpc_python, commit 540012d", "rendered": not args.no_render, **versions,
    }
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")
    print(f"[experiments] wrote {RESULTS}")


if __name__ == "__main__":
    main()
