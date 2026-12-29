"""Multi-seed experiments of the ergodic-control lesson. Writes figures/ergodic_results.json and figures/*.png.

Result files (README section 11):
    figures/ergodic_results.json        the statistics of each group of runs, and the curves that the figures draw
    figures/ergodic_results.paths.npz   the seed-0 paths that the figures draw, in millimetres (int16)
`--figures-only` draws all figures again from these two files.

Run from the repository root (Slurm: slurms/ergodic_control.sh):
    PY="${IMV_DATA:-$HOME/imv_data}/ergodic/venv/bin/python"
    $PY -m fundamentals.ergodic_control.experiments --workers 32
    $PY -m fundamentals.ergodic_control.experiments --workers 4 --quick      # smoke test

Experiments (README sections 6 to 11):
    E0 metric      independent samples: the metric falls as 1/N; the number of coefficients sets the detail
    E1 coverage    empty 6 m x 5 m room, three robot models, ergodic methods against three baselines
    E2 obstacles   Lime room with pillar, crate and divider: HEDAC (sweep of k) against the obstacle-blind SMC
    E3 search      the Lime searches the room for one object; time to detect against the lawnmower sweep
    E4 ilqr        ablation: the regularization weights Q_z and R_v of the LQR problem (4.54)
    E5 damping     ablation: the weight c of the double-integrator SMC law (4.76)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402

from fundamentals.ergodic_control import baselines, hedac, maps, metric, search, smc, systems, trajopt  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
SYSTEMS = ["single_integrator", "double_integrator", "lime_diff_drive"]
SYSTEM_LABEL = {"single_integrator": "single integrator", "double_integrator": "double integrator",
                "lime_diff_drive": "Lime differential drive"}
# One fixed color for each method in all figures (Okabe-Ito palette, safe for color-blind readers, and a gray).
COLOR = {"smc": "#0072B2", "ilqr": "#D55E00", "ilqr_smc": "#CC79A7", "hedac": "#009E73", "hedac_exp": "#56B4E9",
         "lawnmower": "#E69F00", "random_walk": "#999999", "greedy": "#000000"}
LABEL = {"smc": "SMC (closed form)", "ilqr": "iLQR (simple start)", "ilqr_smc": "iLQR (SMC start)",
         "hedac": "HEDAC", "hedac_exp": "HEDAC, exp source", "lawnmower": "lawnmower", "random_walk": "random walk",
         "greedy": "greedy peak"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
                     "lines.linewidth": 1.8, "savefig.dpi": 130})

DEFAULT = {
    "seeds": 10, "search_seeds": 20, "seconds": 180.0, "dt": 0.2, "num_k": 10, "cover_radius": 0.25,
    "ilqr_iters": 240, "hedac_k": 0.3, "hedac_sigma": 0.15, "smc_damping": 0.1,
    "search_seconds": 400.0, "sensor_radius": 0.40, "sensor_rates": [float("inf"), 0.5],
    "k_sweep": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0], "damping_sweep": [0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
    "ilqr_reg_sweep": [[1e-2, 1e-2], [1e-3, 1e-3], [1e-4, 1e-4], [1e-2, 1e-4], [1e-4, 1e-2]],
    "checkpoint_seconds": 5.0,
}
QUICK = {**DEFAULT, "seeds": 2, "search_seeds": 2, "seconds": 60.0, "ilqr_iters": 25, "search_seconds": 120.0,
         "k_sweep": [0.1, 0.3], "damping_sweep": [0.1, 0.5], "ilqr_reg_sweep": [[1e-3, 1e-3]]}


# --- statistics helpers ---------------------------------------------------------------------------

def mean_std(values, with_max: bool = False) -> dict:
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if x.size == 0:
        return {"mean": None, "std": None, "n": 0}
    out = {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if x.size > 1 else 0.0, "n": int(x.size)}
    if with_max:
        out["max"] = float(x.max())
    return out


def short_curve(values) -> list:
    """A curve for the JSON file: 4 significant digits are enough for a figure."""
    return [float(f"{v:.4g}") for v in np.asarray(values, dtype=float)]


def covered_mass_curve(workspace, density, positions, radius: float) -> np.ndarray:
    """After each step: the share of the target mass that lies within `radius` of the path up to now (ours)."""
    grid = workspace.grid
    half = int(np.ceil(radius / grid.resolution))
    mass = density * grid.cell_area
    seen = np.zeros(grid.shape, dtype=bool)
    centers = grid.centers()
    curve, total = np.empty(len(positions)), 0.0
    for i, p in enumerate(positions):
        row, col = grid.cell(p)
        r0, r1 = max(0, row - half), min(grid.shape[0], row + half + 1)
        c0, c1 = max(0, col - half), min(grid.shape[1], col + half + 1)
        near = np.linalg.norm(centers[r0:r1, c0:c1] - p, axis=-1) <= radius
        new = near & ~seen[r0:r1, c0:c1]
        if new.any():
            total += float(mass[r0:r1, c0:c1][new].sum())
            seen[r0:r1, c0:c1] |= new
        curve[i] = total
    return curve


def compact(value):
    """Rounds each float to 6 significant digits, so that the JSON file stays small."""
    if isinstance(value, dict):
        return {key: compact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [compact(item) for item in value]
    if isinstance(value, float) and np.isfinite(value):
        return float(f"{value:.6g}")
    return value


# --- E1 and E2: one coverage run ------------------------------------------------------------------------

def coverage_setup(seed: int, room: str, cfg: dict) -> dict:
    """The problem of one seed: workspace, target density, its coefficients and the start state."""
    rng = np.random.default_rng(seed)
    if room == "empty":
        ws = maps.empty_room()
        lower, upper = ws.grid.lower, ws.grid.upper
    else:
        ws = maps.lime_room()
        lower, upper = ws.free_bounds()
    mixture = maps.random_mixture(rng, lower, upper)
    density = maps.density_on_grid(ws, mixture.pdf, uniform_share=0.0 if room == "empty" else 0.05)
    points = ws.grid.centers().reshape(-1, 2)
    basis = metric.FourierBasis(lower, upper, cfg["num_k"])
    basis20 = metric.FourierBasis(lower, upper, 20)
    free_centers = ws.grid.centers()[ws.free & (ws.distance > 0.5)]
    start = free_centers[rng.integers(len(free_centers))]
    return {
        "ws": ws, "lower": lower, "upper": upper, "density": density, "mixture": mixture,
        "basis": basis, "c": basis.coefficients_from_values(points, density.ravel(), ws.grid.cell_area),
        "basis20": basis20, "c20": basis20.coefficients_from_values(points, density.ravel(), ws.grid.cell_area),
        "start": start, "heading": float(rng.uniform(-np.pi, np.pi)), "points": points,
    }


def limit_ratio(system, states, controls) -> float:
    """The largest use of a limit: 1.0 means the plan touches the limit of the robot."""
    if system.name == "single_integrator":
        return float(np.linalg.norm(controls, axis=1).max() / system.v_max)
    if system.name == "double_integrator":
        return float(max(np.linalg.norm(controls, axis=1).max() / system.a_max,
                         np.linalg.norm(states[:, 2:], axis=1).max() / system.v_max))
    return float(max(np.abs(controls[:, 0]).max() / system.v_max, np.abs(controls[:, 1]).max() / system.w_max))


def run_ilqr(setup: dict, system, x0, steps: int, cfg: dict, init: str, q_z: float = 1e-3, r_v: float = 1e-3):
    """Plans with iLQR, then drives the plan with the tracking controller. Returns (rollout, info)."""
    basis, c, dt = setup["basis"], setup["c"], cfg["dt"]
    if init == "smc":
        warm = systems.simulate(system, smc.SmcController(basis, c, system, dt, damping=cfg["smc_damping"]),
                                x0, steps, dt, lower=setup["lower"], upper=setup["upper"])
        u_init = warm.controls
    else:
        u_init = trajopt.initial_controls(system, x0, steps, dt, target=0.5 * (setup["lower"] + setup["upper"]))
    start = time.perf_counter()
    result = None
    for weight in (1.0, 10.0, 100.0):                # the limit penalty grows in three stages
        cost = trajopt.ErgodicCost(basis, c, system, dt, w_limit=weight)
        result_stage = trajopt.ergodic_ilqr(cost, x0, u_init, max_iters=max(5, cfg["ilqr_iters"] // 3),
                                            q_z=q_z, r_v=r_v)
        u_init = result_stage.controls
        if result is not None:
            result_stage.iterations += result.iterations
            result_stage.metrics = result.metrics + result_stage.metrics
        result = result_stage
    seconds = time.perf_counter() - start
    tracker = trajopt.PlanTracker(system, result.states, result.controls, dt)
    rollout = systems.simulate(system, tracker, x0, steps, dt, lower=setup["lower"], upper=setup["upper"])
    rollout.compute_seconds = seconds
    info = {"planned_metric": float(result.metrics[-1]), "iterations": int(result.iterations),
            "limit_ratio": limit_ratio(system, result.states, result.controls)}
    return rollout, info


def coverage_task(task: dict) -> dict:
    """One run of E1, E2, E4 or E5. `task` holds seed, room, method, system and the configuration."""
    cfg, seed, method = task["cfg"], task["seed"], task["method"]
    setup = coverage_setup(seed, task["room"], cfg)
    ws, basis, c, dt = setup["ws"], setup["basis"], setup["c"], cfg["dt"]
    system = systems.make_system(task["system"])
    x0 = system.initial_state(setup["start"], setup["heading"])
    steps = int(round(cfg["seconds"] / dt))
    workspace_arg = ws if task["room"] != "empty" else None
    bounds = {"lower": setup["lower"], "upper": setup["upper"]}
    info = {}

    def sim(controller):
        return systems.simulate(system, controller, x0, steps, dt, workspace=workspace_arg, **bounds)

    if method == "smc":
        rollout = sim(smc.SmcController(basis, c, system, dt, damping=task.get("damping", cfg["smc_damping"])))
    elif method in ("ilqr", "ilqr_smc"):
        rollout, info = run_ilqr(setup, system, x0, steps, cfg, "smc" if method == "ilqr_smc" else "drift",
                                 q_z=task.get("q_z", 1e-3), r_v=task.get("r_v", 1e-3))
    elif method == "hedac":
        field = hedac.Hedac(ws, setup["density"], diffusion=task.get("k", cfg["hedac_k"]),
                            agent_sigma=cfg["hedac_sigma"])
        rollout = sim(hedac.HedacController(field, system, dt))
    elif method == "lawnmower":
        budget = system.v_max * cfg["seconds"] * (1.0 if system.name == "single_integrator" else 0.9)
        waypoints = baselines.lawnmower_waypoints(ws, baselines.lanes_for_budget(ws, budget), setup["start"])
        rollout = sim(baselines.WaypointController(system, ws, waypoints))
    elif method == "random_walk":
        rollout = sim(baselines.RandomWalkController(system, ws, np.random.default_rng(seed + 10_000), dt))
    elif method == "greedy":
        rollout = sim(baselines.GreedyController(system, ws, lambda: setup["density"], dt))
    else:
        raise ValueError(method)

    positions = rollout.positions
    every = max(1, int(round(cfg["checkpoint_seconds"] / dt)))
    index = np.arange(every - 1, steps, every)
    curve = basis.metric_over_time(positions, c, normalized=True)
    mass = covered_mass_curve(ws, setup["density"], positions, cfg["cover_radius"])
    out = {
        "kind": task["kind"], "seed": seed, "room": task["room"], "method": method, "system": task["system"],
        "times": ((index + 1) * dt).tolist(), "metric_curve": curve[index].tolist(),
        "mass_curve": mass[index].tolist(),
        "metric": float(curve[-1]),
        "metric_tail": float(curve[-max(1, steps // 4):].mean()),       # mean over the last quarter of the run
        "metric_k20": setup["basis20"].trajectory_metric(positions, setup["c20"], normalized=True),
        "mass": float(mass[-1]), "path_length": rollout.path_length, "effort": rollout.effort,
        "compute_seconds": rollout.compute_seconds, "compute_ms_per_step": 1000.0 * rollout.compute_seconds / steps,
        "blocked_fraction": rollout.blocked_steps / steps,
        "iid_reference": float(basis.iid_expected_metric(setup["points"], setup["density"].ravel(),
                                                         ws.grid.cell_area, steps, normalized=True)),
        **{key: task[key] for key in ("k", "damping", "q_z", "r_v") if key in task}, **info,
    }
    if "planned_metric" in out:                      # how much the tracked run differs from the plan
        out["tracking_change"] = abs(out["metric"] - out["planned_metric"]) / out["planned_metric"]
    if seed == 0 and task["kind"] in ("E1", "E2"):
        out["path"] = rollout.states[:, :2].tolist()  # main() keeps only the paths that a figure draws
    return out


# --- E3: one search run ---------------------------------------------------------------------------------

def search_task(task: dict) -> dict:
    cfg, seed, method, rate = task["cfg"], task["seed"], task["method"], task["rate"]
    ws = maps.lime_room()
    rng = np.random.default_rng(seed)
    belief, _ = search.random_belief(rng, ws)
    object_cell = np.unravel_index(rng.choice(belief.size, p=belief.ravel()), belief.shape)
    draw = float(rng.uniform())
    sensor = search.Sensor(cfg["sensor_radius"], rate)
    dt = cfg["dt"]
    result = search.run_search(method, ws, belief, sensor, (0.0, 0.0), cfg["search_seconds"], dt,
                               np.random.default_rng(seed + 10_000), object_cell=object_cell, uniform_draw=draw)
    steps = len(result["curve"])
    every = max(1, int(round(cfg["checkpoint_seconds"] / dt)))
    index = np.arange(every - 1, steps, every)
    out = {
        "kind": "E3", "seed": seed, "method": method, "rate": "perfect" if np.isinf(rate) else rate,
        "times": ((index + 1) * dt).tolist(), "curve": result["curve"][index].tolist(),
        "expected_time": result["expected_time"], "p_detect_end": result["p_detect_end"],
        "time_to_half": result["time_to_half"], "time_to_90": result["time_to_90"],
        "object_time": result["object_time"],
        "object_time_censored": result["object_time"] if result["object_time"] is not None else cfg["search_seconds"],
        "found": result["object_time"] is not None,
        "path_length": result["path_length"], "blocked_fraction": result["blocked_steps"] / steps,
        "compute_ms_per_step": 1000.0 * result["compute_seconds"] / steps,
    }
    if seed == 0:
        out["path"] = np.asarray(result["states"])[:, :2].tolist()
        out["object_xy"] = ws.grid.centers()[object_cell].tolist()
    return out


# --- E0: the metric alone -------------------------------------------------------------------------------

def metric_experiment(cfg: dict) -> dict:
    ws = maps.empty_room()
    basis = metric.FourierBasis(ws.grid.lower, ws.grid.upper, cfg["num_k"])
    points = ws.grid.centers().reshape(-1, 2)
    mixture = maps.random_mixture(np.random.default_rng(0), ws.grid.lower, ws.grid.upper)
    density = maps.density_on_grid(ws, mixture.pdf)
    c = basis.coefficients_from_values(points, density.ravel(), ws.grid.cell_area)
    counts = [50, 200, 800, 3200, 12800, 51200]
    seeds = max(cfg["seeds"], 10)
    probabilities = density.ravel() * ws.grid.cell_area
    rows = []
    for n in counts:
        values = []
        for seed in range(seeds):
            rng = np.random.default_rng(1000 + seed)
            cells = rng.choice(len(points), size=n, p=probabilities)
            samples = points[cells] + rng.uniform(-0.5, 0.5, size=(n, 2)) * ws.grid.resolution
            values.append(basis.trajectory_metric(samples, c, normalized=True))
        rows.append({"samples": n, **mean_std(values),
                     "theory": float(basis.iid_expected_metric(points, density.ravel(), ws.grid.cell_area, n, True))})
    slope = float(np.polyfit(np.log([r["samples"] for r in rows]), np.log([r["mean"] for r in rows]), 1)[0])
    reconstruction = []
    for num_k in (5, 10, 20, 40):
        b = metric.FourierBasis(ws.grid.lower, ws.grid.upper, num_k)
        ck = b.coefficients_from_values(points, density.ravel(), ws.grid.cell_area)
        error = b.reconstruct(ck, points) - density.ravel()
        reconstruction.append({"num_k": num_k, "coefficients": num_k**2,
                               "relative_l2_error": float(np.linalg.norm(error) / np.linalg.norm(density))})
    return {"iid": rows, "slope_log_metric_vs_log_n": slope, "seeds": seeds, "reconstruction": reconstruction}


# --- task list, aggregation ---------------------------------------------------------------------------------

def build_tasks(cfg: dict) -> list:
    tasks = []
    for seed in range(cfg["seeds"]):
        for system in SYSTEMS:
            methods = ["smc", "ilqr", "ilqr_smc", "lawnmower", "random_walk", "greedy"]
            if system != "double_integrator":
                methods.insert(3, "hedac")
            for method in methods:
                tasks.append({"kind": "E1", "room": "empty", "seed": seed, "system": system, "method": method})
        for system in ("single_integrator", "lime_diff_drive"):
            for method in ("smc", "lawnmower", "random_walk", "greedy"):
                tasks.append({"kind": "E2", "room": "lime", "seed": seed, "system": system, "method": method})
            for k in cfg["k_sweep"]:
                tasks.append({"kind": "E2", "room": "lime", "seed": seed, "system": system, "method": "hedac", "k": k})
        for q_z, r_v in cfg["ilqr_reg_sweep"]:
            tasks.append({"kind": "E4", "room": "empty", "seed": seed, "system": "single_integrator",
                          "method": "ilqr", "q_z": q_z, "r_v": r_v})
        for damping in cfg["damping_sweep"]:
            tasks.append({"kind": "E5", "room": "empty", "seed": seed, "system": "double_integrator",
                          "method": "smc", "damping": damping})
    for seed in range(cfg["search_seeds"]):
        for rate in cfg["sensor_rates"]:
            for method in ("hedac", "hedac_exp", "lawnmower", "random_walk", "greedy"):
                tasks.append({"kind": "E3", "seed": seed, "method": method, "rate": rate})
    for task in tasks:
        task["cfg"] = cfg
    return tasks


def run_task(task: dict) -> dict:
    return search_task(task) if task["kind"] == "E3" else coverage_task(task)


def group(results, kind, keys):
    out = {}
    for r in results:
        if r["kind"] == kind:
            out.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    return out


def summarize(results: list, cfg: dict) -> dict:
    scalar = ["metric", "metric_tail", "metric_k20", "mass", "path_length", "effort", "compute_seconds", "compute_ms_per_step",
              "blocked_fraction", "planned_metric", "iterations", "limit_ratio", "tracking_change", "iid_reference"]
    worst_case = ("limit_ratio", "tracking_change")          # the README states the largest value of these two
    summary = {"times": {}, "E1": [], "E2": [], "E3": [], "E4": [], "E5": []}

    def std_curve(curves):
        return curves.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros(curves.shape[1])

    def coverage_row(rows, curves=True, **keys):
        rows = sorted(rows, key=lambda r: r["seed"])
        row = {**keys, "n": len(rows)}
        for name in scalar:
            if name in rows[0]:
                row[name] = mean_std([r[name] for r in rows], with_max=name in worst_case)
        row["log10_metric"] = mean_std([np.log10(r["metric"]) for r in rows])
        row["metric_by_seed"] = [r["metric"] for r in rows]             # seed 0 first: for paired comparisons
        if curves:                                                      # at the times summary["times"]["coverage"]
            summary["times"].setdefault("coverage", rows[0]["times"])
            metric_curves = np.array([r["metric_curve"] for r in rows])
            row["metric_curve_mean"] = short_curve(metric_curves.mean(axis=0))
            row["metric_curve_std"] = short_curve(std_curve(metric_curves))
            row["mass_curve_mean"] = short_curve(np.array([r["mass_curve"] for r in rows]).mean(axis=0))
        return row

    for (system, method), rows in sorted(group(results, "E1", ["system", "method"]).items()):
        summary["E1"].append(coverage_row(rows, system=system, method=method))
    for (system, method, k), rows in sorted(group(results, "E2", ["system", "method", "k"]).items(),
                                            key=lambda item: (item[0][0], item[0][1], item[0][2] or 0.0)):
        summary["E2"].append(coverage_row(rows, system=system, method=method, k=k))
    for (q_z, r_v), rows in sorted(group(results, "E4", ["q_z", "r_v"]).items()):
        summary["E4"].append(coverage_row(rows, curves=False, q_z=q_z, r_v=r_v))
    for (damping,), rows in sorted(group(results, "E5", ["damping"]).items()):
        summary["E5"].append(coverage_row(rows, curves=False, damping=damping))
    for (rate, method), rows in sorted(group(results, "E3", ["rate", "method"]).items(), key=lambda i: str(i[0])):
        rows = sorted(rows, key=lambda r: r["seed"])
        curves = np.array([r["curve"] for r in rows])
        summary["times"].setdefault("search", rows[0]["times"])
        row = {"rate": rate, "method": method, "n": len(rows),
               "curve_mean": short_curve(curves.mean(axis=0)), "curve_std": short_curve(std_curve(curves)),
               "found": int(sum(r["found"] for r in rows)),
               "expected_time_by_seed": [r["expected_time"] for r in rows]}
        for name in ("expected_time", "p_detect_end", "time_to_half", "time_to_90", "object_time_censored",
                     "path_length", "blocked_fraction", "compute_ms_per_step"):
            row[name] = mean_std([r[name] for r in rows])
        summary["E3"].append(row)
    # Paired comparison with the lawnmower sweep: the same seed gives the same belief and the same object.
    paired = []
    by_seed = group(results, "E3", ["rate", "seed"])
    for rate in sorted({key[0] for key in by_seed}, key=str):
        for method in ("hedac", "hedac_exp", "greedy", "random_walk"):
            diffs = []
            for (r, _seed), rows in by_seed.items():
                if r != rate:
                    continue
                lookup = {x["method"]: x for x in rows}
                if method in lookup and "lawnmower" in lookup:
                    diffs.append(lookup["lawnmower"]["expected_time"] - lookup[method]["expected_time"])
            if diffs:
                paired.append({"rate": rate, "method": method, "seconds_saved_vs_lawnmower": mean_std(diffs),
                               "wins": int(np.sum(np.array(diffs) > 0)), "n": len(diffs)})
    summary["E3_paired"] = paired
    return summary


# --- the two result files ------------------------------------------------------------------------------------

PATH_UNIT = 1e-3            # one int16 count is 1 mm: the range of +-32.7 m is enough for a room of 6 m x 5 m
PATH_SCALARS = ("kind", "seed", "system", "method", "k", "rate", "metric", "blocked_fraction", "object_time", "object_xy")


def paths_file(out: Path) -> Path:
    """The path file that belongs to the JSON file `out`: ergodic_results.json -> ergodic_results.paths.npz."""
    return out.with_suffix(".paths.npz")


def drawn_runs(results: list, cfg: dict) -> list:
    """The seed-0 runs with a path in figure 02 (E1), figure 05 (E2) or figure 06 (E3)."""
    seed0 = [r for r in results if r["seed"] == 0 and "path" in r]
    picks = [r for r in seed0 if r["kind"] == "E1"]
    lime = [r for r in seed0 if r["kind"] == "E2" and r["system"] == "lime_diff_drive"]
    for method, k in (("hedac", cfg["hedac_k"]), ("smc", None), ("lawnmower", None)):
        match = [r for r in lime if r["method"] == method]
        exact = [r for r in match if r.get("k") == k]
        picks += (exact or match)[:1]
    picks += [r for r in seed0 if r["kind"] == "E3" and r["rate"] == "perfect" and r["method"] in ("hedac_exp", "lawnmower")]
    return picks


def path_records(runs: list) -> tuple:
    """Splits the drawn runs into JSON records (name and scalars) and int16 arrays (the points, in millimetres)."""
    records, arrays = [], {}
    for r in runs:
        name = "__".join(str(part) for part in (r["kind"], r.get("system", f"rate_{r.get('rate')}"), r["method"],
                                                f"k{r['k']:g}" if r.get("k") is not None else None) if part is not None)
        counts = np.round(np.asarray(r["path"], dtype=float) / PATH_UNIT)
        if np.abs(counts).max() > np.iinfo(np.int16).max:
            raise ValueError(f"path {name} leaves the int16 range")
        arrays[name] = counts.astype(np.int16)
        records.append({"name": name, "points": len(counts), **{key: r[key] for key in PATH_SCALARS if key in r}})
    return records, arrays


def write_results(out: Path, payload: dict, arrays: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(compact(payload)))
    np.savez_compressed(paths_file(out), **arrays)


def read_results(out: Path) -> tuple:
    """Returns (payload, paths). Each path is its JSON record plus "xy", the points in metres."""
    payload = json.loads(out.read_text())
    with np.load(paths_file(out)) as data:
        paths = [{**record, "xy": data[record["name"]].astype(float) * PATH_UNIT} for record in payload["paths"]]
    return payload, paths


# --- figures -----------------------------------------------------------------------------------------------

def save(fig, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def fig_metric(e0: dict, cfg: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    rows = e0["iid"]
    n = np.array([r["samples"] for r in rows])
    axes[0].errorbar(n, [r["mean"] for r in rows], yerr=[r["std"] for r in rows], fmt="o", color=COLOR["smc"],
                     label=f"measured, {e0['seeds']} seeds", capsize=3)
    axes[0].plot(n, [r["theory"] for r in rows], color=INK, linewidth=1.2, label="theory: sum(lam Var f) / N")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("independent samples N")
    axes[0].set_ylabel("ergodic metric (normalized)")
    axes[0].set_title(f"E0: the metric falls as 1/N (slope {e0['slope_log_metric_vs_log_n']:.2f})")
    axes[0].legend()
    rec = e0["reconstruction"]
    axes[1].plot([r["coefficients"] for r in rec], [r["relative_l2_error"] for r in rec], "o-", color=COLOR["ilqr"])
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("number of Fourier coefficients")
    axes[1].set_ylabel("relative error of the rebuilt density")
    axes[1].set_title("E0: more coefficients show finer detail (4.4)")
    save(fig, "01_metric.png")


def draw_room(ax, ws, density, title, path=None, color="#0072B2") -> None:
    extent = [ws.grid.lower[0], ws.grid.upper[0], ws.grid.lower[1], ws.grid.upper[1]]
    ax.imshow(np.where(ws.occupied, np.nan, density), origin="lower", extent=extent, cmap="Greys", alpha=0.9)
    if ws.occupied.any():
        ax.imshow(np.where(ws.occupied, 1.0, np.nan), origin="lower", extent=extent, cmap="copper", vmin=0, vmax=2)
    if path is not None:
        path = np.asarray(path)
        ax.plot(path[:, 0], path[:, 1], color=color, linewidth=0.8)
        ax.plot(path[0, 0], path[0, 1], "o", color=color, markersize=4)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def fig_paths(paths: list, cfg: dict) -> None:
    setup = coverage_setup(0, "empty", cfg)
    methods = ["smc", "ilqr", "ilqr_smc", "hedac", "lawnmower", "random_walk", "greedy"]
    fig, axes = plt.subplots(3, len(methods), figsize=(2.0 * len(methods), 5.6))
    lookup = {(r["system"], r["method"]): r for r in paths if r["kind"] == "E1"}
    for i, system in enumerate(SYSTEMS):
        for j, method in enumerate(methods):
            ax = axes[i, j]
            r = lookup.get((system, method))
            if r is None:
                ax.axis("off")
                ax.text(0.5, 0.5, "no law\n(page 77)", ha="center", va="center", transform=ax.transAxes, color=INK2)
                continue
            draw_room(ax, setup["ws"], setup["density"], f"{LABEL[method]}\nmetric {r['metric']:.4f}",
                      r["xy"], COLOR[method])
        axes[i, 0].set_ylabel(SYSTEM_LABEL[system], fontsize=8)
    fig.suptitle(f"E1, seed 0: paths of {cfg['seconds']:.0f} s in the empty 6 m x 5 m room (gray: target density)",
                 fontsize=10)
    save(fig, "02_paths.png")


def fig_metric_time(summary: dict, cfg: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), sharey=True)
    for ax, system in zip(axes, SYSTEMS):
        t = np.array(summary["times"]["coverage"])
        for row in summary["E1"]:
            if row["system"] != system:
                continue
            mean = np.array(row["metric_curve_mean"])
            ax.plot(t, mean, color=COLOR[row["method"]], label=LABEL[row["method"]],
                    linestyle="--" if row["method"] in ("lawnmower", "random_walk", "greedy") else "-")
        reference = [r for r in summary["E1"] if r["system"] == system][0]["iid_reference"]["mean"]
        steps = cfg["seconds"] / cfg["dt"]
        ax.plot(t, reference * steps / (t / cfg["dt"]), color=INK2, linewidth=1.0, linestyle=":",
                label="independent samples (theory)")
        ax.set_yscale("log")
        ax.set_xlabel("time (s)")
        ax.set_title(SYSTEM_LABEL[system])
    axes[0].set_ylabel("ergodic metric (normalized), mean of seeds")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("E1: the metric of the path up to time t. iLQR curves show the finished plan, driven once.", fontsize=10)
    save(fig, "03_metric_vs_time.png")


def fig_bars(summary: dict, cfg: dict) -> None:
    quantities = [("metric", "final metric (log scale)", True), ("mass", f"target mass within {cfg['cover_radius']} m", False),
                  ("path_length", "path length (m)", False), ("compute_ms_per_step", "compute per step (ms, log scale)", True)]
    fig, axes = plt.subplots(len(quantities), 3, figsize=(12.0, 9.0))
    for col, system in enumerate(SYSTEMS):
        rows = [r for r in summary["E1"] if r["system"] == system]
        order = [m for m in COLOR if any(r["method"] == m for r in rows)]
        for line, (key, label, log) in enumerate(quantities):
            ax = axes[line, col]
            for i, method in enumerate(order):
                row = next(r for r in rows if r["method"] == method)
                mean, std = row[key]["mean"], row[key]["std"]
                lower = min(std, 0.9 * mean) if log else std        # a log axis cannot show mean - std <= 0
                ax.bar(i, mean, yerr=[[lower], [std]], color=COLOR[method], capsize=2)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([LABEL[m].replace(" (", "\n(") for m in order], rotation=40, ha="right", fontsize=6.5)
            if log:
                ax.set_yscale("log")
            if col == 0:
                ax.set_ylabel(label, fontsize=8)
            if line == 0:
                ax.set_title(SYSTEM_LABEL[system])
    fig.suptitle(f"E1: mean and standard deviation over {cfg['seeds']} seeds", fontsize=10)
    fig.tight_layout()
    save(fig, "04_summary.png")


def fig_obstacles(paths: list, summary: dict, cfg: dict) -> None:
    setup = coverage_setup(0, "lime", cfg)
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.2]},
                             constrained_layout=True)
    seed0 = [r for r in paths if r["kind"] == "E2"]
    for ax, method in zip(axes, ("hedac", "smc", "lawnmower")):
        r = next(x for x in seed0 if x["method"] == method)
        draw_room(ax, setup["ws"], setup["density"],
                  f"{LABEL[method]}, seed 0\nmetric {r['metric']:.4f}, blocked {100 * r['blocked_fraction']:.0f} % of steps",
                  r["xy"], COLOR[method])
    ax = axes[3]
    for system, style in (("single_integrator", "o-"), ("lime_diff_drive", "s--")):
        rows = [r for r in summary["E2"] if r["method"] == "hedac" and r["system"] == system]
        ax.errorbar([r["k"] for r in rows], [10 ** r["log10_metric"]["mean"] for r in rows], fmt=style,
                    color=COLOR["hedac"], label=f"HEDAC, {SYSTEM_LABEL[system]}", capsize=2)
        smc_row = next(r for r in summary["E2"] if r["method"] == "smc" and r["system"] == system)
        ax.axhline(10 ** smc_row["log10_metric"]["mean"], color=COLOR["smc"],
                   linestyle="-" if system == "single_integrator" else "--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("diffusion coefficient k (m^2)")
    ax.set_ylabel("final metric (geometric mean)")
    ax.set_title(f"{cfg['seeds']} seeds. Blue lines: SMC, blind to obstacles", fontsize=8)
    ax.legend(fontsize=7)
    fig.suptitle("E2: the Lime room with obstacles (brown). HEDAC goes around them; SMC pushes against them.", fontsize=10)
    save(fig, "05_obstacles.png")


def fig_search(paths: list, summary: dict, cfg: dict) -> None:
    ws = maps.lime_room()
    belief, _ = search.random_belief(np.random.default_rng(0), ws)
    rates = sorted({r["rate"] for r in summary["E3"]}, key=str, reverse=True)
    fig, axes = plt.subplots(1, 2 + len(rates), figsize=(4.3 * (2 + len(rates)), 3.6), constrained_layout=True)
    for ax, method in zip(axes[:2], ("hedac_exp", "lawnmower")):
        r = next(x for x in paths if x["kind"] == "E3" and x["method"] == method and x["rate"] == rates[0])
        draw_room(ax, ws, belief, f"{LABEL[method]}, seed 0: object found after "
                  f"{r['object_time'] if r['object_time'] is not None else float('nan'):.0f} s", r["xy"], COLOR[method])
        ax.plot(*r["object_xy"], "*", color="#D55E00", markersize=12)
    for ax, rate in zip(axes[2:], rates):
        for row in summary["E3"]:
            if row["rate"] != rate:
                continue
            t, mean, std = np.array(summary["times"]["search"]), np.array(row["curve_mean"]), np.array(row["curve_std"])
            ax.plot(t, mean, color=COLOR[row["method"]],
                    label=f"{LABEL[row['method']]}: {row['expected_time']['mean']:.0f} s")
            ax.fill_between(t, mean - std, np.minimum(mean + std, 1.0), color=COLOR[row["method"]], alpha=0.12, linewidth=0)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("probability that the object is found")
        ax.set_title("sensor: first look detects" if rate == "perfect" else f"sensor: detection rate {rate} per second")
        ax.legend(fontsize=7, title="mean time to detect", title_fontsize=7, loc="lower right")
    fig.suptitle(f"E3: the Lime searches its room, {cfg['search_seeds']} seeds (star: hidden object; gray: prior belief)",
                 fontsize=10)
    save(fig, "06_search.png")


def fig_ablations(summary: dict, cfg: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3))
    rows = summary["E4"]
    labels = [f"Qz={r['q_z']:g}\nRv={r['r_v']:g}" for r in rows]
    axes[0].bar(range(len(rows)), [10 ** r["log10_metric"]["mean"] for r in rows], color=COLOR["ilqr"])
    axes[0].set_xticks(range(len(rows)))
    axes[0].set_xticklabels(labels, fontsize=7)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("final metric (geometric mean)")
    axes[0].set_title("E4: iLQR and the weights of (4.54), single integrator")
    rows = summary["E5"]
    axes[1].errorbar([r["damping"] for r in rows], [r["metric"]["mean"] for r in rows],
                     yerr=[r["metric"]["std"] for r in rows], fmt="o-", color=COLOR["smc"], capsize=2)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("weight c of the velocity term in (4.76)")
    axes[1].set_ylabel("final metric")
    axes[1].set_title("E5: SMC for the double integrator")
    save(fig, "07_ablations.png")


def make_figures(payload: dict, paths: list) -> None:
    """Draws figures 01 to 07 from the two result files (see read_results)."""
    cfg, summary = payload["config"], payload["summary"]
    fig_metric(payload["E0"], cfg)
    fig_paths(paths, cfg)
    fig_metric_time(summary, cfg)
    fig_bars(summary, cfg)
    fig_obstacles(paths, summary, cfg)
    fig_search(paths, summary, cfg)
    fig_ablations(summary, cfg)


def print_summary(payload: dict) -> None:
    summary, cfg = payload["summary"], payload["config"]

    def cell(stat, fmt="{:.4f}"):
        return "-" if stat["mean"] is None else f"{fmt.format(stat['mean'])} +- {fmt.format(stat['std'])}"

    print(f"\nE0  slope of log(metric) against log(N): {payload['E0']['slope_log_metric_vs_log_n']:.3f}")
    print(f"\nE1  coverage, empty room, {cfg['seeds']} seeds, {cfg['seconds']:.0f} s")
    print(f"{'system':18s} {'method':12s} {'metric':>18s} {'mass':>14s} {'path m':>12s} {'ms/step':>16s} {'blocked':>8s}")
    for r in summary["E1"]:
        print(f"{r['system']:18s} {r['method']:12s} {cell(r['metric']):>18s} {cell(r['mass'], '{:.2f}'):>14s} "
              f"{cell(r['path_length'], '{:.1f}'):>12s} {cell(r['compute_ms_per_step'], '{:.3f}'):>16s} "
              f"{100 * r['blocked_fraction']['mean']:7.1f}%")
    print(f"\nE2  Lime room with obstacles, {cfg['seeds']} seeds")
    for r in summary["E2"]:
        k = "" if r["k"] is None else f"k={r['k']:g}"
        print(f"{r['system']:18s} {r['method']:12s} {k:8s} metric {cell(r['metric'])}  "
              f"blocked {100 * r['blocked_fraction']['mean']:5.1f}%  mass {cell(r['mass'], '{:.2f}')}")
    print(f"\nE3  search, {cfg['search_seeds']} seeds, {cfg['search_seconds']:.0f} s")
    for r in summary["E3"]:
        print(f"rate {str(r['rate']):8s} {r['method']:12s} expected time {cell(r['expected_time'], '{:.1f}')} s  "
              f"P(found at end) {cell(r['p_detect_end'], '{:.3f}')}  object time {cell(r['object_time_censored'], '{:.1f}')} s"
              f"  found {r['found']}/{r['n']}")
    for r in summary["E3_paired"]:
        print(f"rate {str(r['rate']):8s} {r['method']:12s} saves {cell(r['seconds_saved_vs_lawnmower'], '{:.1f}')} s "
              f"against the lawnmower, wins {r['wins']}/{r['n']}")
    print("\nE4  iLQR weights")
    for r in summary["E4"]:
        print(f"Qz {r['q_z']:g} Rv {r['r_v']:g}  metric {cell(r['metric'])}  iterations {cell(r['iterations'], '{:.0f}')}")
    print("\nE5  SMC double integrator damping")
    for r in summary["E5"]:
        print(f"c {r['damping']:g}  metric {cell(r['metric'])}  path {cell(r['path_length'], '{:.1f}')} m")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--quick", action="store_true", help="2 seeds and short runs: a smoke test")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--figures-only", action="store_true", help="draw the figures again from the two result files")
    args = parser.parse_args(argv)
    cfg = dict(QUICK if args.quick else DEFAULT)
    quick_dir = Path(os.environ.get("TMPDIR", "/tmp"))            # the smoke test leaves no file in the repository
    out = args.out or (quick_dir / "ergodic_results_quick.json" if args.quick else FIG / "ergodic_results.json")
    if args.figures_only:
        payload, paths = read_results(out)
        make_figures(payload, paths)
        print_summary(payload)
        return 0

    start = time.time()
    tasks = build_tasks(cfg)
    print(f"[ergodic] {len(tasks)} runs, {args.workers} workers, quick {args.quick}", flush=True)
    e0 = metric_experiment(cfg)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run_task, tasks, chunksize=1))
    else:
        results = [run_task(t) for t in tasks]
    payload = {
        "meta": {"host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
                 "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                 "workers": args.workers, "wall_seconds": None, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "paper": "arXiv 2609.13295", "quick": args.quick},
        "config": {k: (["inf" if isinstance(x, float) and np.isinf(x) else x for x in v] if k == "sensor_rates" else v)
                   for k, v in cfg.items()},
        "E0": e0, "summary": summarize(results, cfg),
    }
    payload["paths"], arrays = path_records(drawn_runs(results, cfg))
    payload["meta"].update(runs=len(results), paths_file=paths_file(out).name, path_unit_m=PATH_UNIT)
    payload["meta"]["wall_seconds"] = round(time.time() - start, 1)
    write_results(out, payload, arrays)
    payload, paths = read_results(out)            # as with --figures-only: draw from the saved files
    if not args.quick:
        make_figures(payload, paths)
    else:
        print("[ergodic] quick run: no figures (run without --quick for the figures)")
    print_summary(payload)
    print(f"\n[ergodic] wrote {out} ({out.stat().st_size / 1e3:.0f} kB) and {paths_file(out).name} "
          f"({paths_file(out).stat().st_size / 1e3:.0f} kB, {len(paths)} paths) in {payload['meta']['wall_seconds']} s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
