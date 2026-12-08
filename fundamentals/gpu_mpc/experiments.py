"""The measurements of the lesson. Each NumPy number in README.md comes from this file.

Run from the repository root:

    pixi run --frozen -e pora python -m fundamentals.gpu_mpc.experiments

Output: figures/gpu_mpc_results.json and the figures 01 to 07.
The numbers of the upstream GPU programs are in a second file, figures/mpcgpu_upstream_results.json.
The module fundamentals.gpu_mpc.upstream_results writes that file. This module only draws it (figure 07).
The times in milliseconds depend on the machine. Each other number repeats exactly on the same
machine and the same library versions.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from fundamentals.iterative_mpc import scene
from fundamentals.iterative_mpc.controller import MpcConfig, objective
from fundamentals.iterative_mpc.model import Vehicle
from fundamentals.iterative_mpc.path import reference, spline_path

from . import car, fixture, lq, pcg, schur

FIGURES = Path(__file__).resolve().parent / "figures"
RESULTS = FIGURES / "gpu_mpc_results.json"
UPSTREAM = FIGURES / "mpcgpu_upstream_results.json"
TASK1 = Path(__file__).resolve().parents[1] / "iterative_mpc" / "figures" / "iterative_mpc_results.json"
COLORS = {"none": "#8a8a8a", "jacobi": "#bd601c", "stair": "#3078db"}
NAMES = {"none": "no preconditioner", "jacobi": "block Jacobi", "stair": "symmetric stair"}
START = np.array([0.0, 0.3, 0.5, 0.2])  # state of the single-cycle experiments: 0.3 m beside the path


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    return plt


def _track():
    return spline_path(scene.WAYPOINTS_X, scene.WAYPOINTS_Y, scene.PATH_STEP)


def first_cycle_problem(config=None, state=START):
    """The LQ problem of the first planning cycle: the guess is the reference with zero inputs."""
    config = config or MpcConfig()
    ref, _ = reference(_track(), state, scene.TARGET_SPEED, config.horizon, config.dt)
    guess = (np.array(ref), np.zeros((2, config.horizon)))
    return car.car_problem(state, ref, *guess, np.zeros(2), config, Vehicle().wheelbase), ref, guess


def _median_ms(function, repeats=30):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        function()
        times.append(time.perf_counter() - t)
    return 1e3 * float(np.median(times))


# ---------------------------------------------------------------- E1: the KKT system and the Schur system

def e1_systems(results, plt):
    problem, _, _ = first_cycle_problem()
    K, _ = lq.kkt_dense(problem)
    system = schur.schur_system(problem)
    M = system.matrix.dense()
    dz, lam = lq.solve_kkt_dense(problem)
    step = schur.recover_step(problem, system, np.linalg.solve(M, system.rhs.reshape(-1)))
    out = {
        "car": {"steps": problem.steps, "state_size": problem.n, "input_size": problem.m,
                "step_unknowns": problem.primal_size, "multipliers": problem.dual_size, "kkt_size": K.shape[0],
                "kkt_nonzeros": int(np.count_nonzero(K)), "kkt_entries": int(K.size),
                "schur_size": M.shape[0], "schur_nonzeros": int(np.count_nonzero(M)), "schur_entries": int(M.size),
                "schur_smallest_eigenvalue": float(np.linalg.eigvalsh(M).min()),
                "kkt_smallest_eigenvalue": float(np.linalg.eigvalsh(K).min()),
                "step_difference_schur_vs_kkt": float(np.abs(step - dz).max()),
                "model_error_of_step": lq.constraint_error(problem, dz)},
    }
    if fixture.available():
        p = fixture.load()["problem"]
        out["iiwa"] = {"steps": p.steps, "state_size": p.n, "input_size": p.m, "step_unknowns": p.primal_size,
                       "multipliers": p.dual_size, "kkt_size": p.primal_size + p.dual_size}
    results["E1_systems"] = out

    small, _, _ = first_cycle_problem(MpcConfig(horizon_time=1.2))
    Ks, _ = lq.kkt_dense(small)
    Ms = schur.schur_system(small).matrix.dense()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
    for ax, matrix, title in ((axes[0], Ks, f"KKT matrix, {Ks.shape[0]} x {Ks.shape[0]}: not positive definite"),
                              (axes[1], Ms, f"Schur matrix M, {Ms.shape[0]} x {Ms.shape[0]}: positive definite")):
        ax.spy(matrix, markersize=2.2, color="#3078db")
        ax.set_title(title, fontsize=9)
        ax.grid(False)
    n = small.n
    for k in range(1, small.steps + 1):
        axes[1].axhline(k * n - 0.5, color="#c05192", lw=0.4)
        axes[1].axvline(k * n - 0.5, color="#c05192", lw=0.4)
    fig.suptitle("The car problem with 6 steps. Left: step and multipliers together. Right: multipliers only, one block row for each knot.",
                 fontsize=9)
    fig.savefig(FIGURES / "01_kkt_and_schur.png")
    plt.close(fig)


# ---------------------------------------------------------------- E2: what a preconditioner does

def _spectra(matrix):
    return {"none": pcg.preconditioned_spectrum(matrix, None),
            "jacobi": pcg.preconditioned_spectrum(matrix, pcg.block_jacobi(matrix)),
            "stair": pcg.preconditioned_spectrum(matrix, pcg.symmetric_stair(matrix))}


def e2_preconditioners(results, plt):
    cases = {"random, 30 steps, 6 states": schur.schur_system(lq.random_problem(30, 6, 2, seed=0)),
             "car, 25 steps, 6 states": schur.schur_system(first_cycle_problem()[0])}
    if fixture.available():
        data = fixture.load()
        cases["iiwa arm, 63 steps, 14 states (from the GPU)"] = schur.schur_system(data["problem"], inverses=data["inverses"])
    out, curves, spectra = {}, {}, {}
    for label, system in cases.items():
        matrix = system.matrix
        spectrum = _spectra(matrix)
        mu = pcg.jacobi_coupling(matrix)
        row = {"unknowns": int(matrix.blocks * matrix.n), "coupling_mu_max": float(np.abs(mu).max()),
               "condition": {k: float(v[-1] / v[0]) for k, v in spectrum.items()}, "iterations_1e-6": {}}
        row["condition_jacobi_over_stair"] = row["condition"]["jacobi"] / row["condition"]["stair"]
        row["one_plus_mu_max_squared"] = float((1 + np.abs(mu).max()) ** 2)
        curves[label] = {}
        for name, make in pcg.PRECONDITIONERS.items():
            result = pcg.pcg(matrix, system.rhs, make(matrix), rel_tol=1e-6, max_iter=8000, stop="residual",
                             track_residual=True)
            row["iterations_1e-6"][name] = result.iterations
            curves[label][name] = result.residual
        row["stair_over_jacobi_iterations"] = row["iterations_1e-6"]["stair"] / row["iterations_1e-6"]["jacobi"]
        out[label], spectra[label] = row, spectrum
    results["E2_preconditioners"] = out

    labels = list(cases)[1:]
    fig, axes = plt.subplots(1, len(labels), figsize=(4.6 * len(labels), 3.6), squeeze=False)
    for ax, label in zip(axes[0], labels):
        for name, values in spectra[label].items():
            ax.semilogy(np.linspace(0, 1, values.size), values / values.max(), color=COLORS[name], lw=1.6,
                        label=f"{NAMES[name]}: spread {out[label]['condition'][name]:.3g}")
        ax.set(title=label, xlabel="eigenvalues, sorted (share)", ylabel="eigenvalue / largest eigenvalue")
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Eigenvalues of P M. A smaller spread (largest / smallest) means fewer CG iterations.", fontsize=9)
    fig.savefig(FIGURES / "02_spectrum.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(labels), figsize=(4.6 * len(labels), 3.6), squeeze=False)
    for ax, label in zip(axes[0], labels):
        for name, residual in curves[label].items():
            ax.semilogy(np.arange(1, len(residual) + 1), residual, color=COLORS[name], lw=1.4,
                        label=f"{NAMES[name]}: {len(residual)} iterations")
        ax.axhline(1e-6, color="k", lw=0.6, ls=":")
        ax.set(title=label, xlabel="CG iteration", ylabel="|b - M x| / |b|")
        ax.set_xscale("log")
        ax.legend(fontsize=7)
    fig.suptitle("Residual of each CG iteration, start value zero, stop at 1e-6.", fontsize=9)
    fig.savefig(FIGURES / "03_convergence.png")
    plt.close(fig)


# ---------------------------------------------------------------- E3: longer and finer horizons

def e3_horizon(results, plt):
    sweeps = {"longer horizon, step 0.2 s": [MpcConfig(horizon_time=0.2 * n, dt=0.2) for n in (10, 25, 50, 100, 150)],
              "finer step, horizon 5 s": [MpcConfig(horizon_time=5.0, dt=5.0 / n) for n in (10, 25, 50, 100, 200)]}
    out = {}
    for label, configs in sweeps.items():
        rows = []
        for config in configs:
            system = schur.schur_system(first_cycle_problem(config)[0])
            row = {"steps": config.horizon, "dt_s": config.dt, "unknowns": int(system.matrix.blocks * system.matrix.n)}
            for name, make in pcg.PRECONDITIONERS.items():
                row[name] = pcg.pcg(system.matrix, system.rhs, make(system.matrix), rel_tol=1e-6, max_iter=20000,
                                    stop="residual").iterations
            rows.append(row)
        out[label] = rows
    results["E3_horizon"] = out

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))
    for ax, (label, rows) in zip(axes, out.items()):
        steps = [row["steps"] for row in rows]
        for name in pcg.PRECONDITIONERS:
            ax.plot(steps, [row[name] for row in rows], "o-", color=COLORS[name], lw=1.4, ms=4, label=NAMES[name])
        ax.plot(steps, [row["unknowns"] for row in rows], color="k", lw=0.6, ls=":", label="number of unknowns")
        ax.set(title=label, xlabel="steps N", ylabel="CG iterations to 1e-6", xscale="log", yscale="log")
        ax.legend(fontsize=7)
    fig.suptitle("Car problem, first cycle. The work of one iteration grows with N. The GPU runs the N block rows at the same time.",
                 fontsize=9)
    fig.savefig(FIGURES / "04_horizon.png")
    plt.close(fig)


# ---------------------------------------------------------------- E4: the stop rule on one real system

def e4_stop_rule(results, plt):
    if not fixture.available():
        results["E4_stop_rule"] = {"skipped": "no fixture"}
        return
    data = fixture.load()
    matrix, rhs, P = data["gpu_matrix"], data["gpu_rhs"], data["gpu_preconditioner"]
    M = matrix.dense()
    exact = np.linalg.solve(M, rhs.reshape(-1))
    energy = lambda x: float(np.sqrt(max((x - exact) @ M @ (x - exact), 0.0) / (exact @ M @ exact)))
    relative = lambda x: float(np.linalg.norm(rhs.reshape(-1) - M @ x) / np.linalg.norm(rhs))
    lam0, lam1 = data["lambda0"].reshape(-1), data["lambda1"].reshape(-1)
    out = {"source": {"gpu": data["gpu"], "job": data["job"], "commit": data["commit"], "solve_index": data["solve_index"],
                      "rho": data["rho"], "accepted_alpha": abs(data["accepted_alpha"])},
           "rule": {"abs_tol_on_eta": fixture.PCG_ABS_TOL, "max_iter": fixture.PCG_MAX_ITER},
           "start_value": {"relative_residual": relative(lam0), "energy_error": energy(lam0),
                           "relative_error": float(np.linalg.norm(lam0 - exact) / np.linalg.norm(exact))},
           "gpu_result": {"relative_residual": relative(lam1), "energy_error": energy(lam1),
                          "relative_error": float(np.linalg.norm(lam1 - exact) / np.linalg.norm(exact))}}
    traces = {}
    for dtype in (np.float64, np.float32):
        trace = {"residual": [], "energy": []}

        def record(x, trace=trace):
            x = x.astype(np.float64)
            trace["residual"].append(relative(x))
            trace["energy"].append(energy(x))

        args = dict(abs_tol=fixture.PCG_ABS_TOL, rel_tol=0.0, stop="eta")
        warm = pcg.pcg(matrix.astype(dtype), rhs.astype(dtype), P.astype(dtype), x0=lam0.astype(dtype),
                       max_iter=fixture.PCG_MAX_ITER, **args)
        long_run = pcg.pcg(matrix.astype(dtype), rhs.astype(dtype), P.astype(dtype), x0=lam0.astype(dtype), abs_tol=0.0,
                           rel_tol=0.0, max_iter=400, stop="eta", callback=record)
        cold = pcg.pcg(matrix.astype(dtype), rhs.astype(dtype), P.astype(dtype), max_iter=5000, **args)
        x = warm.x.reshape(-1).astype(np.float64)
        name = np.dtype(dtype).name
        out[name] = {"iterations_warm": warm.iterations, "iterations_cold": cold.iterations,
                     "cold_reaches_limit_of_167": bool(cold.iterations >= fixture.PCG_MAX_ITER),
                     "relative_residual_at_stop": relative(x), "energy_error_at_stop": energy(x),
                     "difference_to_gpu_result": float(np.linalg.norm(x - lam1) / np.linalg.norm(lam1)),
                     "best_relative_residual_in_400_iterations": float(min(trace["residual"])),
                     "best_energy_error_in_400_iterations": float(min(trace["energy"]))}
        traces[name] = {"eta": np.abs(long_run.eta), **trace, "stop": warm.iterations}
    plain = schur.schur_system(data["problem"], inverses=data["inverses"])
    out["iterations_to_residual_1e-6_float64"] = {
        f"{name}_{start}": pcg.pcg(plain.matrix, plain.rhs, make(plain.matrix), x0=x0, rel_tol=1e-6, max_iter=8000,
                                   stop="residual").iterations
        for name, make in pcg.PRECONDITIONERS.items() for start, x0 in (("cold", None), ("warm", data["lambda0"]))}
    results["E4_stop_rule"] = out

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for ax, (name, trace) in zip(axes, traces.items()):
        its = np.arange(1, len(trace["residual"]) + 1)
        ax.semilogy(np.arange(len(trace["eta"])), trace["eta"], color="#c05192", lw=1.3, label="eta = r' P r (what the GPU code tests)")
        ax.semilogy(its, trace["residual"], color="#bd601c", lw=1.3, label="|b - M x| / |b| (true residual)")
        ax.semilogy(its, trace["energy"], color="#3078db", lw=1.3, label="error in the energy norm, relative")
        ax.axhline(fixture.PCG_ABS_TOL, color="#c05192", lw=0.6, ls=":")
        ax.axvline(trace["stop"], color="k", lw=0.8, ls="--")
        ax.annotate(f"stop: iteration {trace['stop']}", (trace["stop"], 3e-9), xytext=(6, 0), textcoords="offset points", fontsize=7)
        ax.set(title=f"{name}, start value of the GPU", xlabel="CG iteration", ylim=(1e-9, 30))
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("One real system of the arm task (64 knots). The rule eta < 5e-5 stops early: the error is small, the residual is not.",
                 fontsize=9)
    fig.savefig(FIGURES / "05_stop_rule.png")
    plt.close(fig)


# ---------------------------------------------------------------- E5: the same step as the QP of iterative_mpc

def e5_car_step(results, plt):
    config = MpcConfig(track_half_width=0.0, slack="hard")
    problem, ref, (xg, ug) = first_cycle_problem(config)
    system = schur.schur_system(problem)
    result = pcg.pcg(system.matrix, system.rhs, pcg.symmetric_stair(system.matrix), rel_tol=1e-11, stop="residual")
    x, u = car.apply_step(problem, xg, ug, schur.recover_step(problem, system, result.x))
    out = {"objective_schur_pcg": objective(config, x, u, ref, np.zeros(2)), "cg_iterations_to_1e-11": result.iterations}
    try:
        from fundamentals.iterative_mpc.controller import IterativeMpc

        wide = Vehicle(max_speed=1e3, max_acc=1e3, max_d_acc=1e4, max_steer=1.4, max_d_steer=1e4)
        plan = IterativeMpc(wide, config).solve(START, ref, solver="CLARABEL", guess=(xg, ug), commit=False)
        out.update(objective_qp_solver=float(plan.cost), state_difference_m=float(np.abs(x - plan.x).max()),
                   input_difference=float(np.abs(u - plan.u).max()), qp_solver="CLARABEL through CVXPY, limits set very wide")
    except Exception as error:  # no CVXPY in this environment
        out["qp_solver"] = f"not available: {type(error).__name__}"
    real = Vehicle()
    out["step_against_real_limits"] = {
        "planned_acceleration_max": float(np.abs(u[0]).max()), "limit_acceleration": real.max_acc,
        "planned_steering_max_rad": float(np.abs(u[1]).max()), "limit_steering_rad": real.max_steer,
        "planned_steering_rate_max_rad_s": float(np.abs(np.diff(np.hstack(([0.0], u[1])))).max() / config.dt),
        "limit_steering_rate_rad_s": real.max_d_steer}
    results["E5_car_step"] = out


# ---------------------------------------------------------------- E6: the car drives a lap

def e6_car_lap(results, plt):
    track = _track()
    out, runs = {}, {}
    for label, iterations in (("1 linear system for each cycle", 1), ("3 linear systems for each cycle", 3)):
        run = car.run_lap(car.PcgMpc(config=MpcConfig(), sqp_iterations=iterations), track, scene.START,
                          scene.TARGET_SPEED, count=True)
        out[label] = car.lap_summary(run)
        runs[label] = run
    out["settings"] = {"cg_stop": "relative residual 1e-6", "limits_in_the_plan": "none",
                       "limits_on_the_car": "the first input is cut to the actuator limits"}
    if TASK1.exists():
        task1 = json.loads(TASK1.read_text())
        lap = task1.get("E8_frames", {}).get("world frame", {})
        out["iterative_mpc_reference"] = {
            "source": "fundamentals/iterative_mpc/figures/iterative_mpc_results.json, E8_frames, world frame",
            **{key: lap.get(key) for key in ("cte_rmse_m", "cte_max_m", "time_s", "cycles", "solve_ms_median")},
            "limits_in_the_plan": "speed, inputs, input rates, lane with slack"}
    results["E6_car_lap"] = out

    label = "3 linear systems for each cycle"
    run = runs[label]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.7))
    axes[0].plot(track.xy[0], track.xy[1], color="#8a8a8a", lw=1.0, label="path")
    axes[0].plot(run["states"][0], run["states"][1], color="#3078db", lw=1.4, label="car")
    axes[0].set(title=f"lap: RMS cross-track error {out[label]['cte_rmse_m'] * 100:.1f} cm", xlabel="x (m)", ylabel="y (m)", aspect="equal")
    axes[0].legend(fontsize=7)
    cycles = np.arange(len(run["systems"]))
    for name in pcg.PRECONDITIONERS:
        axes[1].plot(cycles, [cycle[0][f"{name}_cold"] for cycle in run["systems"]], color=COLORS[name], lw=1.0, label=NAMES[name])
    axes[1].set(title="system 1 of each cycle, zero start", xlabel="control cycle", ylabel="CG iterations to 1e-6")
    axes[1].legend(fontsize=7)
    later = [record for cycle in run["systems"][1:] for record in cycle[1:]]
    width = 0.38
    for offset, start, alpha in ((-width / 2, "cold", 0.45), (width / 2, "warm", 1.0)):
        values = [np.mean([record[f"{name}_{start}"] for record in later]) for name in pcg.PRECONDITIONERS]
        bars = axes[2].bar(np.arange(3) + offset, values, width, color=[COLORS[n] for n in pcg.PRECONDITIONERS], alpha=alpha,
                           label=f"{start} start")
        axes[2].bar_label(bars, fmt="%.0f", fontsize=7)
    axes[2].set_xticks(np.arange(3), [NAMES[n] for n in pcg.PRECONDITIONERS], fontsize=7)
    axes[2].set(title="systems 2 and 3 of each cycle, mean", ylabel="CG iterations to 1e-6")
    axes[2].legend(fontsize=7)
    fig.suptitle("The car of fundamentals/iterative_mpc with a Schur complement and CG in place of the QP solver (no limits in the plan).",
                 fontsize=9)
    fig.savefig(FIGURES / "06_car_lap.png")
    plt.close(fig)


# ---------------------------------------------------------------- E7: how long the NumPy code takes

def e7_numpy_time(results, plt):
    problem, _, _ = first_cycle_problem()
    system = schur.schur_system(problem)
    P = pcg.symmetric_stair(system.matrix)
    solve = lambda: pcg.pcg(system.matrix, system.rhs, P, rel_tol=1e-6, stop="residual")
    iterations = solve().iterations
    out = {"note": "NumPy on one CPU, float64. These times show the cost of this teaching code. They are not a result of MPCGPU.",
           "car": {"unknowns": problem.dual_size, "schur_build_ms": _median_ms(lambda: schur.schur_system(problem)),
                   "preconditioner_build_ms": _median_ms(lambda: pcg.symmetric_stair(system.matrix)),
                   "pcg_ms": _median_ms(solve), "pcg_iterations": iterations,
                   "dense_kkt_solve_ms": _median_ms(lambda: lq.solve_kkt_dense(problem), 10)}}
    out["car"]["pcg_us_per_iteration"] = 1e3 * out["car"]["pcg_ms"] / iterations
    if fixture.available():
        data = fixture.load()
        matrix, rhs, Pg = data["gpu_matrix"], data["gpu_rhs"], data["gpu_preconditioner"]
        args = dict(x0=data["lambda0"], abs_tol=fixture.PCG_ABS_TOL, rel_tol=0.0, max_iter=fixture.PCG_MAX_ITER, stop="eta")
        iterations = pcg.pcg(matrix, rhs, Pg, **args).iterations
        out["iiwa"] = {"unknowns": data["problem"].dual_size,
                       "schur_build_ms": _median_ms(lambda: schur.schur_system(data["problem"], inverses=data["inverses"])),
                       "preconditioner_build_ms": _median_ms(lambda: fixture.gpu_style_preconditioner(matrix, data["rho"])),
                       "pcg_ms": _median_ms(lambda: pcg.pcg(matrix, rhs, Pg, **args)), "pcg_iterations": iterations,
                       "dense_schur_solve_ms": _median_ms(lambda: np.linalg.solve(matrix.dense(), rhs.reshape(-1)), 10)}
        out["iiwa"]["pcg_us_per_iteration"] = 1e3 * out["iiwa"]["pcg_ms"] / iterations
    results["E7_numpy_time"] = out


# ---------------------------------------------------------------- figure 07: the upstream GPU numbers

def figure_upstream(plt):
    if not UPSTREAM.exists():
        return False
    data = json.loads(UPSTREAM.read_text())
    rows = {int(n): row for n, row in data["horizons"].items() if "speedup_mean" in row}
    if not rows:
        return False
    knots = sorted(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
    for backend, color, name in (("qdldl", "#bd601c", "QDLDL on the CPU"), ("pcg", "#3078db", "PCG on the GPU")):
        stats = [rows[n]["timing"][backend]["linsys_us"] for n in knots]
        axes[0].plot(knots, [s["mean"] for s in stats], "o-", color=color, lw=1.5, ms=4, label=f"{name}, mean")
        axes[0].plot(knots, [s["median"] for s in stats], "o--", color=color, lw=1.0, ms=3, label=f"{name}, median")
        axes[0].fill_between(knots, [s["p10"] for s in stats], [s["p90"] for s in stats], color=color, alpha=0.12)
    axes[0].set(xscale="log", yscale="log", xlabel="knots N", ylabel="time of one linear solve (microseconds)",
                title="band: 10 % to 90 % of the solves")
    axes[0].set_xticks(knots, [str(n) for n in knots])
    axes[0].minorticks_off()
    axes[0].legend(fontsize=7)
    x = np.arange(len(knots))
    axes[1].bar(x - 0.27, [rows[n]["paper_speedup"] for n in knots], 0.27, color="#8a8a8a", label="paper, figure 4 (RTX 4090, 2023 code)")
    axes[1].bar(x, [rows[n]["speedup_mean"] for n in knots], 0.27, color="#3078db", label="this run, ratio of the means")
    axes[1].bar(x + 0.27, [rows[n]["speedup_median"] for n in knots], 0.27, color="#168874", label="this run, ratio of the medians")
    axes[1].set_xticks(x, [str(n) for n in knots])
    axes[1].set(xlabel="knots N", ylabel="QDLDL time / PCG time", title="speedup of the linear solve")
    axes[1].legend(fontsize=7)
    fig.suptitle(f"Numbers of the upstream programs: pick-and-place task, {data['meta'].get('gpu', 'GPU')}, {data['meta'].get('cpu', 'CPU')}.",
                 fontsize=9)
    fig.savefig(FIGURES / "07_upstream_gpu.png")
    plt.close(fig)
    return True


EXPERIMENTS = {"E1": e1_systems, "E2": e2_preconditioners, "E3": e3_horizon, "E4": e4_stop_rule, "E5": e5_car_step,
               "E6": e6_car_lap, "E7": e7_numpy_time}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="local", help="label of the machine in the results file")
    parser.add_argument("--only", nargs="*", help="run only these experiments, for example: E2 E4")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    plt = _plt()
    results = json.loads(RESULTS.read_text()) if args.only and RESULTS.exists() else {}
    start = time.time()
    for name, function in EXPERIMENTS.items():
        if args.only and name not in args.only:
            continue
        t = time.time()
        function(results, plt)
        print(f"{name}: {time.time() - t:.1f} s", flush=True)
    drawn = figure_upstream(plt)
    import scipy

    cpu = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), "") \
        if Path("/proc/cpuinfo").exists() else platform.processor()
    results["meta"] = {"host": args.host, "cpu": cpu, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "wall_seconds": round(time.time() - start, 1), "python": platform.python_version(),
                       "numpy": np.__version__, "scipy": scipy.__version__, "figure_07_drawn": drawn,
                       "upstream": "A2R-Lab/MPCGPU, commit 3a55f78", "fixture": fixture.available()}
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
