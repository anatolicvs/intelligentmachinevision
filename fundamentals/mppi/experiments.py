"""The experiments of the MPPI lesson. Each number of the lesson comes from this file.

Run from the repository root:

    pixi run --frozen -e pora python -m fundamentals.mppi.experiments
    pixi run --frozen -e pora python -m fundamentals.mppi.experiments --quick          # reduced mode
    pixi run --frozen -e pora python -m fundamentals.mppi.experiments --only E3 E6     # some experiments
    pixi run --frozen -e pora python -m fundamentals.mppi.experiments --host node-a --workers 8

It writes figures/mppi_results.json, the figures 01 to 07 and two animations.
With --only it reads the old results file first and replaces the named experiments.

    E1  the weights of one cycle for five temperatures
    E2  a linear system: MPPI against the LQR optimum, for more and more samples
    E3  the lap for 30 to 10 000 samples, and the three knobs temperature, noise, smoothing
    E4  MPPI against the iterative MPC on the same car, track and cost
    E5  obstacles: moving, standing, and two at once
    E6  the time of one cycle against the number of samples, NumPy and JAX
    E7  a start with the wrong heading
"""

import argparse
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path as FilePath

import numpy as np

from ..closed_loop.lqr import lqr_discrete_finite
from ..iterative_mpc import scene
from ..iterative_mpc.controller import IterativeMpc, MpcConfig, objective
from ..iterative_mpc.model import rollout as model_rollout
from ..iterative_mpc.model import step
from ..iterative_mpc.path import reference, spline_path
from ..iterative_mpc.simulate import run_kinematic
from . import car as C
from . import core, viz
from .controller import CAR_CONFIG, CarMppi
from .simulate import input_change_rms, run_mppi

FIGURES = FilePath(__file__).resolve().parent / "figures"
RESULTS_NAME = "mppi_results.json"
TEMPERATURES = (0.1, 1.0, 10.0, 100.0, 1000.0)
CHICANE = (  # two standing obstacles, one on each side of the path, 1.6 m apart
    {"distance": 6.2, "speed": 0.0, "radius": 0.3, "lateral_offset": 0.25},
    {"distance": 7.8, "speed": 0.0, "radius": 0.3, "lateral_offset": -0.25},
)
SCENES = {
    "moving": scene.OBSTACLES,
    "standing": tuple({**obstacle, "speed": 0.0} for obstacle in scene.OBSTACLES),
    "two at once": CHICANE,
}


def make_track():
    return spline_path(scene.WAYPOINTS_X, scene.WAYPOINTS_Y, scene.PATH_STEP)


def _map(function, jobs, workers):
    """Runs the jobs one after the other, or in `workers` fresh processes."""
    jobs = list(jobs)
    if workers <= 1 or len(jobs) <= 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("spawn")) as pool:
        return list(pool.map(function, jobs))


def _stats(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return {"mean": float(values.mean()), "std": float(values.std()), "min": float(values.min()),
            "max": float(values.max())}


def driven_cost(run, target_speed=scene.TARGET_SPEED, problem=None):
    """Mean cost of one driven cycle, with the weights of the planning cost.

    cross-track, heading and speed error of the state after the cycle, the input and its change.
    The along-track error has no meaning for a driven path, so it is not in this number.
    """
    problem = problem or C.CarProblem()
    q, r, rd = problem.state_cost, np.array(problem.input_cost), np.array(problem.input_rate_cost)
    change = np.diff(np.hstack((np.zeros((2, 1)), run.inputs)), axis=1)
    cost = (q[1] * run.cte**2 + q[3] * run.heading_error**2 + q[2] * (run.states[2, 1:] - target_speed) ** 2
            + (r[:, None] * run.inputs**2).sum(axis=0) + (rd[:, None] * change**2).sum(axis=0))
    return float(cost.mean())


def settle_time(run, band=0.1, hold=10):
    """First time from which the cross-track error stays inside `band` meters for `hold` cycles. None: never."""
    inside = np.abs(run.cte) < band
    for i in range(len(inside) - hold + 1):
        if inside[i:i + hold].all():
            return float(run.t[i])
    return None


def lap_numbers(run):
    """The numbers of one run that the tables use."""
    summary = run.summary()
    rough = input_change_rms(run)
    out = {key: summary[key] for key in ("reached", "time_s", "cte_rmse_m", "cte_max_m", "heading_rmse_deg",
                                         "solve_ms_median", "min_clearance_m", "slack_max_m", "solver_failures")}
    out.update(acc_change_rms=float(rough[0]), steer_change_rms_deg=float(np.degrees(rough[1])),
               driven_cost=driven_cost(run), settle_s=settle_time(run), min_speed=float(run.states[2].min()),
               path_m=float(np.hypot(*np.diff(run.states[:2], axis=1)).sum()),
               stand_still_share=float(np.mean(np.abs(run.states[2, 1:]) < 0.05)))
    if "effective_samples" in run.extra:
        out["effective_samples"] = float(np.mean(run.extra["effective_samples"]))
        out["plan_cost_median"] = float(np.median(run.extra["plan_cost"]))
    return out


def lap_job(job):
    """One closed-loop run in its own process. `job` is a dict; see the callers."""
    track = make_track()
    options = {"start": job.get("start", scene.START), "obstacles": job.get("obstacles", ()),
               "max_time": job.get("max_time", 80.0)}
    if job["controller"] == "mpc":
        run = run_kinematic(IterativeMpc(), track, **options, **job.get("solve", {}))
    else:
        mppi = CarMppi(backend=job.get("backend", "numpy"), seed=job.get("seed", 0),
                       slots=job.get("slots", 1), **job.get("changes", {}))
        run = run_mppi(mppi, track, sensor=job.get("sensor", "nearest"), **options)
    numbers = lap_numbers(run)
    if job.get("trace"):
        numbers["_trace"] = {"t": run.t, "cte": run.cte, "inputs": run.inputs, "states": run.states,
                             "clearance": run.clearance}
    return numbers


def _each_run(rows, keys=("reached", "time_s", "cte_max_m", "min_clearance_m", "path_m", "stand_still_share",
                          "effective_samples")):
    """One short dict for each seed, so that a run that fails stays visible next to the means."""
    return [{"seed": seed, **{key: row[key] for key in keys if row.get(key) is not None}}
            for seed, row in enumerate(rows)]


def _mean_over_seeds(rows, keys=("cte_rmse_m", "cte_max_m", "heading_rmse_deg", "time_s", "acc_change_rms",
                                 "steer_change_rms_deg", "driven_cost", "effective_samples", "plan_cost_median",
                                 "solve_ms_median")):
    out = {key: float(np.mean([row[key] for row in rows])) for key in keys if key in rows[0]}
    out["cte_rmse_std"] = float(np.std([row["cte_rmse_m"] for row in rows]))
    out["reached_share"] = float(np.mean([row["reached"] for row in rows]))
    out["seeds"] = len(rows)
    return out


# ------------------------------------------------------------------ E1: the weights


def capture_cycle(track, cycles=17, seed=0, samples=1000):
    """Drives `cycles` cycles and keeps each thing of the last one, for the drawings of one cycle."""
    mppi = CarMppi(samples=samples, seed=seed)
    state, s_hint = np.array(scene.START, dtype=float), None
    for index in range(cycles):
        ref, s_hint = reference(track, state, scene.TARGET_SPEED, mppi.horizon, mppi.dt, s_hint)
        if index == cycles - 1:
            last_states, _ = C.rollout(mppi.car, state, mppi.engine.nominal[None], mppi.last_input)
            plan = mppi.plan(state, ref, keep_samples=True)
            return {"state": state, "ref": ref, "last_plan_xy": last_states[0, :, :2].T,
                    "fan_xy": plan.sample_states[:, :, :2], "costs": plan.costs, "weights": plan.weights,
                    "new_plan_xy": plan.states[:, :2].T, "plan_cost": plan.cost,
                    "next_state": step(state, plan.inputs[0], mppi.dt, mppi.car.wheelbase), "car": mppi.car}
        plan = mppi.plan(state, ref)
        state = step(state, plan.inputs[0], mppi.dt, mppi.car.wheelbase)


def e1_weights(quick=False, workers=1):
    """One real cycle with 1000 rollouts. The same costs, weighed with five temperatures."""
    cycle = capture_cycle(make_track())
    costs = cycle["costs"]
    rows = []
    for temperature in TEMPERATURES:
        weights = core.information_weights(costs, temperature)
        rows.append({"temperature": temperature, "effective_samples": core.effective_samples(weights),
                     "largest_weight": float(weights.max()),
                     "rollouts_for_half_the_weight": int(np.searchsorted(np.cumsum(np.sort(weights)[::-1]), 0.5) + 1)})
    return {
        "samples": int(len(costs)), "temperature_of_the_lesson": CAR_CONFIG.temperature,
        "cost_min": float(costs.min()), "cost_median": float(np.median(costs)), "cost_max": float(costs.max()),
        "cost_of_the_new_plan": cycle["plan_cost"], "rows": rows, "_plot": cycle,
    }


def plot_e1(result, folder):
    plt = viz._pyplot()
    cycle = result["_plot"]
    track, costs = make_track(), cycle["costs"]
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.05]})
    spread = cycle["fan_xy"].reshape(-1, 2)
    lo, hi = spread.min(axis=0) - 0.25, spread.max(axis=0) + 0.25
    for ax, temperature in zip(axes[:3], (1.0, 10.0, 100.0)):
        weights = core.information_weights(costs, temperature)
        viz.draw_track(ax, track, cycle["car"].track_inner)
        viz.draw_fan(ax, cycle["fan_xy"], weights, 150, np.random.default_rng(0))
        new_plan = np.einsum("k,ktd->td", weights, cycle["fan_xy"])
        ax.plot(new_plan[:, 0], new_plan[:, 1], color="k", lw=0.9, ls=":", zorder=5, label="weighted mean of the rollouts")
        viz.draw_car(ax, cycle["state"])
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_title(f"temperature {temperature:g}: {core.effective_samples(weights):.0f} of {len(costs)} rollouts count",
                     fontsize=9)
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].legend(fontsize=6.5, loc="upper left")
    ax = axes[3]
    extra = np.sort(costs - costs.min())
    for temperature, style in zip((1.0, 10.0, 100.0), ("-", "--", ":")):
        ax.plot(extra, np.exp(-extra / temperature), style, color=viz.COLORS["weight"], label=f"temperature {temperature:g}")
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("cost above the best rollout")
    ax.set_ylabel("weight before the scaling to sum 1")
    ax.set_title("the weight of each rollout", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = FilePath(folder) / "01_weights.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ E2: the LQR optimum


def _double_integrator(horizon, dt=0.1):
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.0], [dt]])
    Q, Qf = np.diag([1.0, 0.1]), np.diag([5.0, 1.0])

    def roll(x0, tries):
        states = np.empty((tries.shape[0], horizon + 1, 2))
        states[:, 0] = x0
        for t in range(horizon):
            states[:, t + 1] = states[:, t] @ A.T + tries[:, t] @ B.T
        return states, tries

    def cost(states, applied):
        middle, last = states[:, 1:-1], states[:, -1]
        return np.einsum("kti,ij,ktj->k", middle, Q, middle) + np.einsum("ki,ij,kj->k", last, Qf, last)

    return A, B, Q, Qf, roll, cost


def lqr_job(job):
    """The largest input error of MPPI against the LQR, for one number of samples and one seed."""
    samples, seed, horizon, temperature, sigma, rounds = job
    A, B, Q, Qf, roll, cost = _double_integrator(horizon)
    x0 = np.array([1.0, 0.0])
    gains, _ = lqr_discrete_finite(A, B, Q, np.array([[temperature / (2.0 * sigma**2)]]), Qf, horizon)
    x, exact = x0.copy(), []
    for t in range(horizon):
        exact.append(-gains[t] @ x)
        x = A @ x + B @ exact[-1]
    config = core.MppiConfig(horizon=horizon, samples=samples, temperature=temperature, sigma=(sigma,), alpha=0.0)
    mppi = core.Mppi(config, roll, cost, seed=seed)
    for _ in range(rounds):
        plan = mppi.plan(x0)
        mppi.nominal = plan.raw_inputs  # the state stays, so the plan stays: no shift
    return {"error": float(np.max(np.abs(plan.raw_inputs - np.array(exact)))), "first_input": float(plan.raw_inputs[0, 0]),
            "first_input_lqr": float(exact[0][0])}


def e2_lqr(quick=False, workers=1):
    """A double integrator with a quadratic cost and no limit. MPPI with alpha = 0 against the LQR."""
    sample_counts = (100, 1000, 10000) if quick else (100, 1000, 10000, 100000)
    seeds = 3 if quick else 5
    horizon, temperature, sigma, rounds = 10, 1.0, 1.0, 4
    jobs = [(samples, seed, horizon, temperature, sigma, rounds) for samples in sample_counts for seed in range(seeds)]
    done = _map(lqr_job, jobs, workers)
    rows = []
    for i, samples in enumerate(sample_counts):
        part = done[i * seeds:(i + 1) * seeds]
        rows.append({"samples": samples, "error_median": float(np.median([p["error"] for p in part])),
                     "error_max": float(np.max([p["error"] for p in part]))})
    slope = float(np.polyfit(np.log10(sample_counts), np.log10([row["error_median"] for row in rows]), 1)[0])
    return {"system": "double integrator, dt 0.1 s, horizon 10 steps, start [1, 0]", "temperature": temperature,
            "sigma": sigma, "lqr_input_price_R": temperature / (2.0 * sigma**2), "rounds": rounds, "seeds": seeds,
            "first_input_lqr": done[0]["first_input_lqr"], "rows": rows, "slope_log_error_against_log_samples": slope}


def plot_e2(result, folder):
    plt = viz._pyplot()
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    samples = np.array([row["samples"] for row in result["rows"]], dtype=float)
    errors = np.array([row["error_median"] for row in result["rows"]])
    ax.loglog(samples, errors, "o-", color=viz.COLORS["weight"], label="MPPI, median of the seeds")
    ax.loglog(samples, errors[0] * np.sqrt(samples[0] / samples), "k--", lw=0.9, label="1 / sqrt(samples)")
    ax.set_xlabel("samples K")
    ax.set_ylabel("largest input error against the LQR")
    ax.set_title(f"slope {result['slope_log_error_against_log_samples']:.2f}", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    path = FilePath(folder) / "02_lqr.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ E3: samples and knobs


def e3_samples(quick=False, workers=1):
    """Laps without obstacles. First for more and more samples, then one knob at a time."""
    sample_counts = (100, 1000) if quick else (30, 100, 300, 1000, 3000, 10000)
    seeds = 2 if quick else 5
    knob_seeds = 1 if quick else 3
    base_sigma = np.array(CAR_CONFIG.sigma)
    knobs = {
        "temperature": [{"temperature": value} for value in ((1.0, 10.0, 100.0) if quick else TEMPERATURES)],
        "sigma_scale": [{"sigma": tuple(float(s) for s in base_sigma * scale)}
                        for scale in ((0.5, 1.0, 2.0) if quick else (0.25, 0.5, 1.0, 2.0, 4.0))],
        "smooth_window": [{"smooth_window": value} for value in ((1, 3) if quick else (1, 3, 5, 10))],
    }
    jobs = [{"controller": "mppi", "seed": seed, "changes": {"samples": samples}}
            for samples in sample_counts for seed in range(seeds)]
    for changes in (change for values in knobs.values() for change in values):
        jobs += [{"controller": "mppi", "seed": seed, "changes": changes} for seed in range(knob_seeds)]
    jobs.append({"controller": "mpc"})  # the line to compare with
    done = _map(lap_job, jobs, workers)
    out = {"seeds": seeds, "by_samples": [], "knobs": {}, "knob_seeds": knob_seeds,
           "mpc_cte_rmse_m": done[-1]["cte_rmse_m"],
           "defaults": {"samples": CAR_CONFIG.samples, "temperature": CAR_CONFIG.temperature,
                        "sigma": list(CAR_CONFIG.sigma), "smooth_window": CAR_CONFIG.smooth_window}}
    at = 0
    for samples in sample_counts:
        out["by_samples"].append({"samples": samples, **_mean_over_seeds(done[at:at + seeds])})
        at += seeds
    for name, values in knobs.items():
        out["knobs"][name] = []
        for changes in values:
            value = changes[name] if name != "sigma_scale" else round(changes["sigma"][0] / base_sigma[0], 4)
            out["knobs"][name].append({"value": value, **_mean_over_seeds(done[at:at + knob_seeds])})
            at += knob_seeds
    return out


def plot_e3(result, folder):
    plt = viz._pyplot()
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.3))
    rows = result["by_samples"]
    samples = [row["samples"] for row in rows]
    ax = axes[0]
    ax.errorbar(samples, [row["cte_rmse_m"] for row in rows], yerr=[row["cte_rmse_std"] for row in rows], marker="o",
                color=viz.COLORS["weight"], capsize=3, label="MPPI, mean and spread of the seeds")
    ax.axhline(result["mpc_cte_rmse_m"], color=viz.COLORS["mpc"], ls="--", label="iterative MPC")
    ax.set_xscale("log")
    ax.set_xlabel("samples K")
    ax.set_ylabel("cross-track error RMS (m)")
    ax.legend(fontsize=7)
    for ax, name, label in zip(axes[1:], ("temperature", "sigma_scale", "smooth_window"),
                               ("temperature", "noise, times the lesson value", "smoothing window (steps)")):
        knob = result["knobs"][name]
        values = [row["value"] for row in knob]
        ax.plot(values, [row["cte_rmse_m"] for row in knob], "o-", color=viz.COLORS["weight"], label="cross-track error RMS (m)")
        ax.set_xlabel(label)
        if name != "smooth_window":
            ax.set_xscale("log")
        twin = ax.twinx()
        twin.plot(values, [row["steer_change_rms_deg"] for row in knob], "s--", color=viz.COLORS["trail"],
                  label="steering change RMS (deg)")
        twin.set_ylabel("steering change RMS (deg)", color=viz.COLORS["trail"], fontsize=8)
        ax.legend(fontsize=7, loc="upper center")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path = FilePath(folder) / "03_samples_and_knobs.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ E4: against the iterative MPC


def _true_cost(problem, state, inputs, ref):
    """The cost of an input sequence (T, 2) when the true model drives it from `state`."""
    states, applied = C.rollout(problem, state, inputs[None], np.zeros(2))
    return float(C.total_cost(np, problem, states, applied, ref, np.zeros(2), C.NO_OBSTACLES, C.NO_MASK)[0])


def gap_job(job):
    """MPPI repeats its cycle at one fixed state. Returns the cost of the plan after each cycle."""
    state, samples, seed, rounds = job
    track = make_track()
    mppi = CarMppi(samples=samples, seed=seed)
    ref, _ = reference(track, np.array(state), scene.TARGET_SPEED, mppi.horizon, mppi.dt)
    costs = []
    for _ in range(rounds):
        plan = mppi.plan(np.array(state), ref, commit=False)
        mppi.engine.nominal = plan.inputs.copy()  # keep the plan in place: the state does not move
        costs.append(plan.cost)
    return costs


def e4_comparison(quick=False, workers=1):
    """Both controllers on the same car, the same track and the same cost."""
    seeds = 2 if quick else 5
    jobs = [{"controller": "mpc", "trace": True}]
    jobs += [{"controller": "mppi", "seed": seed, "trace": seed == 0} for seed in range(seeds)]
    done = _map(lap_job, jobs, workers)
    traces = {"mpc": done[0].pop("_trace"), "mppi": done[1].pop("_trace")}
    mpc = done[0]
    mppi = _mean_over_seeds(done[1:])

    # How far is one plan from the best plan? Three states of the MPC lap; the MPC iterates until it stands still.
    track, problem = make_track(), C.CarProblem()
    rounds = 10 if quick else 30
    sample_counts = (100, 1000) if quick else (100, 1000, 10000)
    gap_seeds = 2 if quick else 5
    states = [traces["mpc"]["states"][:, i] for i in ((0, 20) if quick else (0, 20, 60))]
    gaps = []
    for state in states:
        ref, _ = reference(track, state, scene.TARGET_SPEED, MpcConfig().horizon, MpcConfig().dt)
        controller = IterativeMpc()
        plan = controller.solve(state, ref, max_iter=20, tolerance=1e-5, eps=1e-6)
        # Both numbers below come from the true model: it drives the planned inputs, then the cost function counts.
        best = _true_cost(problem, state, plan.u.T, ref)
        check = objective(MpcConfig(), model_rollout(state, plan.u, problem.dt, problem.wheelbase), plan.u, ref, np.zeros(2))
        first = _true_cost(problem, state, IterativeMpc().solve(state, ref, max_iter=1).u.T, ref)
        row = {"state": [round(float(v), 3) for v in state], "mpc_cost_converged": float(best),
               "mpc_cost_converged_by_the_mpc_lesson": float(check), "mpc_iterations": int(plan.iterations),
               "mpc_cost_one_qp": float(first), "mppi": []}
        curves = _map(gap_job, [(tuple(state), samples, seed, rounds) for samples in sample_counts
                                for seed in range(gap_seeds)], workers)
        for i, samples in enumerate(sample_counts):
            curve = np.median(np.array(curves[i * gap_seeds:(i + 1) * gap_seeds]), axis=0)
            row["mppi"].append({"samples": samples, "cost_after_1": float(curve[0]),
                                "cost_after_5": float(curve[min(4, rounds - 1)]), "cost_after_all": float(curve[-1]),
                                "rounds": rounds, "above_best_percent_after_all": float(100.0 * (curve[-1] / best - 1.0)),
                                "_curve": curve})
        gaps.append(row)
    return {"mpc": mpc, "mppi": mppi, "mppi_seeds": seeds, "mppi_samples": CAR_CONFIG.samples, "gap": gaps,
            "_plot": traces}


def plot_e4(result, folder):
    plt = viz._pyplot()
    track, traces = make_track(), result["_plot"]
    fig = plt.figure(figsize=(15.0, 5.2))
    grid = plt.GridSpec(3, 3, figure=fig, width_ratios=[1.25, 1.0, 0.9])
    ax = fig.add_subplot(grid[:, 0])
    viz.draw_track(ax, track, C.CarProblem().track_inner)
    ax.plot(*traces["mpc"]["states"][:2], color=viz.COLORS["mpc"], lw=1.3, label="iterative MPC")
    ax.plot(*traces["mppi"]["states"][:2], color=viz.COLORS["weight"], lw=1.3, label="MPPI, seed 0")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=7, loc="center")
    ax.set_title("one lap", fontsize=9)
    rows = ((lambda t: t["cte"], "cross-track\nerror (m)"), (lambda t: t["inputs"][0], "acceleration\n(m/s$^2$)"),
            (lambda t: np.degrees(t["inputs"][1]), "steering\n(deg)"))
    for i, (pick, label) in enumerate(rows):
        ax = fig.add_subplot(grid[i, 1])
        ax.plot(traces["mpc"]["t"], pick(traces["mpc"]), color=viz.COLORS["mpc"], lw=1.0)
        ax.plot(traces["mppi"]["t"], pick(traces["mppi"]), color=viz.COLORS["weight"], lw=1.0)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.3)
    ax.set_xlabel("time (s)")
    ax = fig.add_subplot(grid[:, 2])
    gap = result["gap"][min(1, len(result["gap"]) - 1)]
    for entry, style in zip(gap["mppi"], (":", "--", "-")):
        ax.plot(np.arange(1, len(entry["_curve"]) + 1), entry["_curve"], style, color=viz.COLORS["weight"],
                label=f"MPPI, {entry['samples']} samples")
    ax.axhline(gap["mpc_cost_converged"], color=viz.COLORS["mpc"], ls="--", label="iterative MPC, converged")
    ax.axhline(gap["mpc_cost_one_qp"], color=viz.COLORS["mpc"], ls=":", label="iterative MPC, one QP")
    ax.set_yscale("log")
    ax.set_xlabel("cycles at the same state")
    ax.set_ylabel("cost of the plan")
    ax.set_title("how near is the plan to the best plan?", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    path = FilePath(folder) / "04_comparison.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ E5: obstacles


def e5_obstacles(quick=False, workers=1):
    """Three scenes. The MPC and MPPI get the nearest obstacle. MPPI can also take all obstacles."""
    seeds = 2 if quick else 5
    out, traces = {"seeds": seeds, "safety_margin_m": C.CarProblem().safety_margin, "scenes": {}}, {}
    names = ("moving", "two at once") if quick else tuple(SCENES)
    for name in names:
        obstacles = SCENES[name]
        jobs = [{"controller": "mpc", "obstacles": obstacles, "trace": True}]
        for sensor in ("nearest", "all"):
            jobs += [{"controller": "mppi", "obstacles": obstacles, "sensor": sensor, "seed": seed,
                      "slots": len(obstacles), "trace": seed == 0} for seed in range(seeds)]
        done = _map(lap_job, jobs, workers)
        traces[name] = {"mpc": done[0].pop("_trace"), "nearest": done[1].pop("_trace"),
                        "all": done[1 + seeds].pop("_trace")}
        entry = {"mpc": done[0]}
        for sensor, part in (("nearest", done[1:1 + seeds]), ("all", done[1 + seeds:])):
            clear = [row["min_clearance_m"] for row in part]
            entry[f"mppi_{sensor}"] = {
                **_mean_over_seeds(part), "min_clearance_m": _stats(clear), "runs": _each_run(part),
                "runs_that_touch": int(np.sum(np.array(clear) < 0.0)),
                "runs_inside_the_margin": int(np.sum(np.array(clear) < C.CarProblem().safety_margin - 1e-9)),
            }
        out["scenes"][name] = entry
    out["_plot"] = traces
    return out


def plot_e5(result, folder):
    plt = viz._pyplot()
    track, problem = make_track(), C.CarProblem()
    names = list(result["_plot"])
    fig, axes = plt.subplots(2, len(names), figsize=(5.0 * len(names), 6.4), squeeze=False,
                             gridspec_kw={"height_ratios": [2.2, 1.0]})
    for column, name in enumerate(names):
        traces, obstacles = result["_plot"][name], SCENES[name]
        ax = axes[0, column]
        viz.draw_track(ax, track, problem.track_inner)
        for key, color, label in (("mpc", viz.COLORS["mpc"], "iterative MPC"),
                                  ("nearest", viz.COLORS["weight"], "MPPI, nearest obstacle"),
                                  ("all", viz.COLORS["plan"], "MPPI, all obstacles")):
            trace = traces[key]
            ax.plot(*trace["states"][:2], color=color, lw=1.2, label=label)
            axes[1, column].plot(trace["t"], trace["clearance"], color=color, lw=1.1)
        # Each obstacle is drawn where it is when the MPC car is nearest to it.
        mpc = traces["mpc"]
        for i in range(len(obstacles)):
            tracks = np.array([scene.obstacle_states(obstacles, track, t + 0.2)[i] for t in mpc["t"]])
            nearest = int(np.argmin(np.hypot(tracks[:, 0] - mpc["states"][0, 1:], tracks[:, 1] - mpc["states"][1, 1:])))
            viz.draw_obstacles(ax, [tracks[nearest]], problem.clearance, label=i == 0)
        ax.set_title(f"scene: {name}", fontsize=9)
        ax.set_xlim(1.5, 11.5)
        ax.set_ylim(-1.0, 5.2)
        ax.set_xlabel("x (m)")
        low = axes[1, column]
        low.axhline(problem.safety_margin, color="k", ls=":", lw=0.9, label="safety margin")
        low.axhline(0.0, color=viz.COLORS["obstacle"], lw=0.9, label="touch")
        low.set_ylim(-0.1, 1.0)
        low.set_xlim(0.0, 16.0)
        low.set_xlabel("time (s)")
        low.grid(alpha=0.3)
    axes[0, 0].set_ylabel("y (m)")
    axes[1, 0].set_ylabel("free distance to the\nnearest obstacle (m)")
    axes[0, 0].legend(fontsize=7, loc="lower right")
    axes[1, 0].legend(fontsize=7)
    fig.tight_layout()
    path = FilePath(folder) / "05_obstacles.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ E6: the time of one cycle


def time_cycles(backend, samples, repeats, track):
    """Median wall time of one cycle in milliseconds, and the time of the first call."""
    mppi = CarMppi(backend=backend, samples=samples, seed=0)
    state = np.array(scene.START, dtype=float)
    ref, _ = reference(track, state, scene.TARGET_SPEED, mppi.horizon, mppi.dt)
    t0 = time.perf_counter()
    mppi.plan(state, ref)
    first = time.perf_counter() - t0
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        mppi.plan(state, ref)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1e3), float(first * 1e3)


def e6_timing(quick=False, workers=1, backends=None):
    """One process, one cycle after the other. Run it on a machine that does nothing else."""
    track = make_track()
    out = {"cores_for_this_process": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
           "horizon": CAR_CONFIG.horizon, "repeats": 5 if quick else 30, "engines": {}}
    if backends is None:
        backends = ["numpy"]
        try:
            import jax  # noqa: F401

            backends.append("jax")
        except ImportError:
            out["jax"] = "not installed"
    limits = {"numpy": (1000, 10000) if quick else (100, 300, 1000, 3000, 10000, 30000),
              "jax": (1000, 10000) if quick else (100, 300, 1000, 3000, 10000, 30000, 100000)}
    for backend in backends:
        name = backend
        if backend == "jax":
            import jax

            from .core_jax import device

            name = f"jax on {device()}"
            out["jax_version"] = jax.__version__
            out["jax_device"] = device()
            out["jax_64_bit"] = bool(jax.config.jax_enable_x64)
        rows = []
        for samples in limits[backend]:
            median, first = time_cycles(backend, samples, out["repeats"], track)
            rows.append({"samples": samples, "cycle_ms_median": median, "first_call_ms": first})
        out["engines"][name] = rows
    if "jax" in backends:  # how far is the 32-bit JAX plan from the NumPy plan, for the same noise?
        state = np.array(scene.START, dtype=float)
        ref, _ = reference(track, state, scene.TARGET_SPEED, CAR_CONFIG.horizon, C.CarProblem().dt)
        noise = core.sample_noise(np.random.default_rng(0), 1000, CAR_CONFIG.horizon, CAR_CONFIG.sigma)
        a = CarMppi(backend="numpy").plan(state, ref, noise=noise)
        b = CarMppi(backend="jax").plan(state, ref, noise=noise)
        out["jax_against_numpy_largest_input_difference"] = float(np.max(np.abs(a.inputs - b.inputs)))
        # One whole lap with the JAX engine, for a usual and for a large number of samples.
        out["jax_laps"] = []
        for samples in (1000,) if quick else (1000, 10000, 100000):
            run = run_mppi(CarMppi(backend="jax", samples=samples, seed=0), track, max_time=10.0 if quick else 80.0)
            numbers = lap_numbers(run)
            out["jax_laps"].append({"samples": samples, **{key: numbers[key] for key in (
                "reached", "cte_rmse_m", "steer_change_rms_deg", "solve_ms_median", "effective_samples")}})
    mpc = run_kinematic(IterativeMpc(), track, max_time=10.0 if quick else 80.0).summary()
    out["mpc_cycle_ms_median"] = mpc["solve_ms_median"]
    return out


def plot_e6(result, folder, extra=None):
    plt = viz._pyplot()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    styles = {"numpy": ("o-", viz.COLORS["trail"])}
    engines = dict(result["engines"])
    for other in extra or ():
        engines.update(other["engines"])
    for name, rows in engines.items():
        style, color = styles.get(name, ("s--", viz.COLORS["weight"] if "cpu" in name else viz.COLORS["plan"]))
        ax.loglog([row["samples"] for row in rows], [row["cycle_ms_median"] for row in rows], style, color=color, label=name)
    ax.axhline(result["mpc_cycle_ms_median"], color=viz.COLORS["mpc"], ls="--", label="iterative MPC, one QP")
    ax.axhline(200.0, color="k", ls=":", lw=0.8, label="the control cycle, 200 ms")
    ax.set_xlabel("samples K")
    ax.set_ylabel("time of one cycle (ms)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = FilePath(folder) / "06_timing.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ E7: the wrong heading


def e7_wrong_heading(quick=False, workers=1):
    """The car starts on the path but looks 90, 135 or 180 degrees away from it."""
    seeds = 2 if quick else 5
    angles = (180,) if quick else (90, 135, 180)
    out, traces = {"seeds": seeds, "lane_inner_m": C.CarProblem().track_inner, "angles": []}, {}
    for angle in angles:
        start = (0.0, 0.3, 0.0, float(np.radians(angle)))
        jobs = [{"controller": "mpc", "start": start, "trace": True, "max_time": 60.0}]
        jobs += [{"controller": "mppi", "start": start, "seed": seed, "trace": seed == 0, "max_time": 60.0}
                 for seed in range(seeds)]
        done = _map(lap_job, jobs, workers)
        traces[angle] = {"mpc": done[0].pop("_trace"), "mppi": done[1].pop("_trace")}
        part = done[1:]
        out["angles"].append({
            "start_heading_deg": angle,
            "mpc": {key: done[0][key] for key in ("reached", "time_s", "cte_max_m", "settle_s", "min_speed",
                                                  "solver_failures")},
            "mppi": {"reached_share": float(np.mean([row["reached"] for row in part])),
                     "time_s": float(np.mean([row["time_s"] for row in part])),
                     "cte_max_m": _stats([row["cte_max_m"] for row in part]),
                     "settle_s": _stats([row["settle_s"] for row in part if row["settle_s"] is not None]),
                     "min_speed": _stats([row["min_speed"] for row in part]), "runs": _each_run(part)},
        })
    out["_plot"] = traces
    return out


def plot_e7(result, folder):
    plt = viz._pyplot()
    track, traces = make_track(), result["_plot"]
    fig, axes = plt.subplots(1, len(traces), figsize=(4.6 * len(traces), 3.9), squeeze=False)
    for ax, (angle, trace) in zip(axes[0], traces.items()):
        viz.draw_track(ax, track, C.CarProblem().track_inner)
        for key, color, label in (("mpc", viz.COLORS["mpc"], "iterative MPC"), ("mppi", viz.COLORS["weight"], "MPPI, seed 0")):
            states = trace[key]["states"]
            ax.plot(states[0], states[1], color=color, lw=1.3, label=label)
            back = states[2] < -0.05
            ax.plot(states[0][back], states[1][back], ".", color=viz.COLORS["obstacle"], ms=4,
                    label="drives backward" if key == "mppi" else None)
        viz.draw_car(ax, (0.0, 0.3, 0.0, np.radians(angle)))
        ax.set_xlim(-2.6, 3.4)
        ax.set_ylim(-2.2, 2.6)
        ax.set_title(f"start heading {angle} degrees", fontsize=9)
        ax.set_xlabel("x (m)")
    axes[0, 0].set_ylabel("y (m)")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    path = FilePath(folder) / "07_wrong_heading.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ animations


def cycle_animation(folder):
    """The five moments of one cycle, as one image (00) and as a small animation (08). Returns {file: bytes}."""
    track, folder = make_track(), FilePath(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cycle = capture_cycle(track)
    spread = cycle["fan_xy"].reshape(-1, 2)
    lo, hi = spread.min(axis=0), spread.max(axis=0)
    middle, half = (lo + hi) / 2.0, max(hi[0] - lo[0], (hi[1] - lo[1]) / 0.6) / 2.0 + 0.3
    view = (middle[0] - half, middle[0] + half, middle[1] - 0.6 * half, middle[1] + 0.6 * half)
    frames = viz.cycle_frames(track, cycle["car"], cycle["state"], cycle["last_plan_xy"], cycle["fan_xy"],
                              cycle["weights"], cycle["new_plan_xy"], cycle["next_state"], view)
    size = viz.save_gif([f for frame in frames for f in (frame,) * 3], folder / "08_one_cycle.gif", frame_ms=500,
                        hold_last=2)
    plt = viz._pyplot()
    fig, axes = plt.subplots(1, 5, figsize=(20.0, 2.6))
    for ax, frame in zip(axes, frames):
        ax.imshow(frame)
        ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0, wspace=0.01)
    fig.savefig(folder / "00_one_cycle.png", dpi=100)
    plt.close(fig)
    return {"08_one_cycle.gif": size}


def drive_animation(folder, quick=False):
    """A drive past the moving obstacles with the fan of rollouts (09). Returns {file: bytes} and the drive time."""
    track, folder = make_track(), FilePath(folder)
    folder.mkdir(parents=True, exist_ok=True)
    mppi = CarMppi(samples=CAR_CONFIG.samples, seed=0)
    run = run_mppi(mppi, track, obstacles=scene.OBSTACLES, max_time=6.0 if quick else 13.0, keep_plans=True,
                   keep_samples=True)
    start = 0 if quick else 6
    size = viz.run_gif(track, mppi.car, run, scene.OBSTACLES, folder / "09_drive.gif",
                       cycles=range(start, len(run.t), 1), view=2.6)
    return {"09_drive.gif": size}, float(len(run.t) * run.dt)


def animations(folder, quick=False):
    """Both animations. Returns their numbers for the results file."""
    sizes = cycle_animation(folder)
    drive, seconds = drive_animation(folder, quick)
    return {"files_bytes": {**sizes, **drive}, "drive_seconds": seconds, "drive_samples": CAR_CONFIG.samples,
            "rollouts_drawn": 90}


# ------------------------------------------------------------------ run and report


EXPERIMENTS = {"E1": ("E1_weights", e1_weights), "E2": ("E2_lqr", e2_lqr), "E3": ("E3_samples", e3_samples),
               "E4": ("E4_comparison", e4_comparison), "E5": ("E5_obstacles", e5_obstacles),
               "E6": ("E6_timing", e6_timing), "E7": ("E7_wrong_heading", e7_wrong_heading)}


def _clean(value):
    """Drops the plot data and turns NumPy numbers into plain numbers with 6 digits."""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items() if not str(key).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.6g}")
    if isinstance(value, np.integer):
        return int(value)
    return value


def machine(host="local"):
    cpu = "unknown"
    cpuinfo = FilePath("/proc/cpuinfo")
    if cpuinfo.exists():
        names = [line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith("model name")]
        cpu = names[0] if names else cpu
    import scipy

    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    for name in ("cvxpy", "osqp", "jax", "matplotlib"):
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            versions[name] = None
    return {"host": host, "cpu": cpu, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "upstream": "MizuhoAOKI/python_simple_mppi, commit ee3e3bf", **versions}


PLOTS = {"E1": lambda raw, folder: plot_e1(raw, folder), "E2": lambda raw, folder: plot_e2(raw, folder),
         "E3": lambda raw, folder: plot_e3(raw, folder), "E4": lambda raw, folder: plot_e4(raw, folder),
         "E5": lambda raw, folder: plot_e5(raw, folder), "E7": lambda raw, folder: plot_e7(raw, folder)}


def run_experiment(short, results, quick=False, workers=1, folder=FIGURES, figures=True):
    """Runs one experiment ("E1" to "E7"), puts its numbers into `results` and draws its figure.

    Returns the path of the figure, or None. The notebook calls this function once for each section.
    """
    folder = FilePath(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name, function = EXPERIMENTS[short]
    raw = function(quick=quick, workers=1 if short == "E6" else workers)
    results[name] = _clean(raw)
    results[name]["quick"] = bool(quick)
    if not figures:
        return None
    if short == "E6":
        return plot_e6(raw, folder, [results[key] for key in results if key.startswith("E6_timing_")])
    return PLOTS[short](raw, folder)


def save_results(results, folder=FIGURES, host="local", **meta):
    """Writes the results file. Returns its path."""
    results["meta"] = {**machine(host), **meta}
    path = FilePath(folder) / RESULTS_NAME
    path.write_text(json.dumps(results, indent=1) + "\n")
    return path


def run_all(quick=False, workers=1, only=None, folder=FIGURES, host="local", figures=True, results=None, log=print):
    """Runs the experiments, writes the results file and the figures. Returns the results dict."""
    results = dict(results or {})
    t_all = time.perf_counter()
    for short in EXPERIMENTS:
        if only and short not in only:
            continue
        t0 = time.perf_counter()
        run_experiment(short, results, quick, workers, folder, figures)
        log(f"[mppi] {short} done in {time.perf_counter() - t0:.1f} s")
    if figures and (not only or "GIF" in only):
        results["animations"] = _clean(animations(folder, quick))
        log("[mppi] animations done")
    save_results(results, folder, host, quick=bool(quick), workers=workers,
                 wall_seconds=round(time.perf_counter() - t_all, 1))
    return results


NOT_REPEATABLE = ("meta", "E6_timing", "animations")  # wall times and file sizes change from run to run


def differences(a, b, path="", skip=("solve_ms_median", "quick"), tolerance=0.0):
    """The entries where two results differ, as text lines. Timing entries are not compared.

    tolerance: two numbers are equal when they differ by this share of the larger one, or by less.
    """
    lines = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key in skip or (not path and str(key).startswith(NOT_REPEATABLE)):
                continue
            if key not in a or key not in b:
                lines.append(f"{path}/{key}: only in one file")
            else:
                lines += differences(a[key], b[key], f"{path}/{key}", skip, tolerance)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            lines += differences(x, y, f"{path}[{i}]", skip, tolerance)
    elif a != b:
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
        if not (numbers and abs(a - b) <= tolerance * max(abs(a), abs(b))):
            lines.append(f"{path}: {a} != {b}")
    return lines


def summary_lines(results):
    """The headline numbers as text lines. The notebook and this module print the same lines."""
    lines = []
    if "E1_weights" in results:
        e1 = results["E1_weights"]
        lines.append("E1 rollouts that count, by temperature: " + ", ".join(
            f"{row['temperature']:g} -> {row['effective_samples']:.1f}" for row in e1["rows"]))
    if "E2_lqr" in results:
        e2 = results["E2_lqr"]
        lines.append("E2 input error against the LQR, by samples: " + ", ".join(
            f"{row['samples']} -> {row['error_median']:.4f}" for row in e2["rows"])
            + f"; slope {e2['slope_log_error_against_log_samples']:.2f}")
    if "E3_samples" in results:
        lines.append("E3 cross-track error RMS (m), by samples: " + ", ".join(
            f"{row['samples']} -> {row['cte_rmse_m']:.4f}" for row in results["E3_samples"]["by_samples"]))
    if "E4_comparison" in results:
        e4 = results["E4_comparison"]
        lines.append(f"E4 lap: MPC cross-track RMS {e4['mpc']['cte_rmse_m']:.4f} m, steering change RMS "
                     f"{e4['mpc']['steer_change_rms_deg']:.2f} deg; MPPI {e4['mppi']['cte_rmse_m']:.4f} m, "
                     f"{e4['mppi']['steer_change_rms_deg']:.2f} deg")
        gap = e4["gap"][min(1, len(e4["gap"]) - 1)]
        lines.append("E4 plan cost above the converged MPC plan (%), by samples: " + ", ".join(
            f"{entry['samples']} -> {entry['above_best_percent_after_all']:.1f}" for entry in gap["mppi"]))
    if "E5_obstacles" in results:
        for name, entry in results["E5_obstacles"]["scenes"].items():
            lines.append(f"E5 {name}: smallest free distance (m): MPC {entry['mpc']['min_clearance_m']:.3f}, "
                         f"MPPI nearest {entry['mppi_nearest']['min_clearance_m']['min']:.3f}, "
                         f"MPPI all {entry['mppi_all']['min_clearance_m']['min']:.3f}; share of the MPPI runs at the "
                         f"goal: {entry['mppi_nearest']['reached_share']:.1f} and {entry['mppi_all']['reached_share']:.1f}")
    for key in sorted(k for k in results if k.startswith("E6_timing")):
        e6 = results[key]
        for name, rows in e6["engines"].items():
            lines.append(f"{key.split('_')[0]} cycle time (ms), {name}: " + ", ".join(
                f"{row['samples']} -> {row['cycle_ms_median']:.2f}" for row in rows))
        lines.append(f"{key.split('_')[0]} cycle time (ms), iterative MPC: {e6['mpc_cycle_ms_median']:.2f}")
        for lap in e6.get("jax_laps", ()):
            lines.append(f"{key.split('_')[0]} lap with the JAX engine, {lap['samples']} samples: cross-track RMS "
                         f"{lap['cte_rmse_m']:.4f} m, {lap['solve_ms_median']:.2f} ms for each cycle")
    if "E7_wrong_heading" in results:
        for entry in results["E7_wrong_heading"]["angles"]:
            lines.append(f"E7 start heading {entry['start_heading_deg']} deg: largest cross-track error (m): "
                         f"MPC {entry['mpc']['cte_max_m']:.2f}, MPPI {entry['mppi']['cte_max_m']['mean']:.2f}; "
                         f"share of the MPPI runs at the goal: {entry['mppi']['reached_share']:.1f}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="reduced mode: fewer samples, seeds and scenes")
    parser.add_argument("--only", nargs="*", help="run only these experiments, for example: E3 E6 GIF")
    parser.add_argument("--host", default="local", help="label of the machine in the results file")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--out", default=str(FIGURES), help="folder for the results file and the figures")
    parser.add_argument("--timing-key", help="store E6 under E6_timing_<KEY> and keep the other results (for a GPU run)")
    parser.add_argument("--compare", nargs=2, metavar="FILE", help="compare two results files; timing is not compared")
    parser.add_argument("--tolerance", type=float, default=0.0, help="with --compare: allowed relative difference")
    args = parser.parse_args()
    if args.compare:
        first, second = (json.loads(FilePath(name).read_text()) for name in args.compare)
        lines = differences(first, second, tolerance=args.tolerance)
        print("\n".join(lines) if lines else "[mppi] the two results files hold the same numbers (timing not compared)")
        print(f"[mppi] {len(lines)} entries differ by more than the relative tolerance {args.tolerance:g}")
        raise SystemExit(1 if lines else 0)
    out = FilePath(args.out)
    old = json.loads((out / RESULTS_NAME).read_text()) if (out / RESULTS_NAME).exists() else {}
    if not (args.only or args.timing_key):  # a full run keeps only the timing entries of other machines
        old = {key: value for key, value in old.items() if key.startswith("E6_timing_")}
    if args.timing_key:
        timing = _clean(e6_timing(quick=args.quick, backends=["jax"]))
        timing["meta"] = machine(args.host)
        timing["quick"] = bool(args.quick)
        old[f"E6_timing_{args.timing_key}"] = timing
        (out / RESULTS_NAME).write_text(json.dumps(old, indent=1) + "\n")
        if "E6_timing" in old:
            plot_e6(old["E6_timing"], out, [old[key] for key in old if key.startswith("E6_timing_")])
        results = old
    else:
        results = run_all(args.quick, args.workers, args.only, out, args.host, results=old)
    print("\n".join(summary_lines(results)))
    print(f"[mppi] results: {out / RESULTS_NAME}")


if __name__ == "__main__":
    main()
