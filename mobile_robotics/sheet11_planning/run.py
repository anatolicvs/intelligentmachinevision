"""Sheet 11: run the tasks and the planning studies; write figures/*.png and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet11_planning/run.py                     # full study
  pixi run --frozen -e pora python mobile_robotics/sheet11_planning/run.py --quick             # about a minute
  pixi run --frozen -e pora python mobile_robotics/sheet11_planning/run.py --workers 8         # parallel processes
  pixi run --frozen -e pora python mobile_robotics/sheet11_planning/run.py --target exercise   # your exercise.py
The full study needs several CPU minutes (the DWA sweep). On a Slurm cluster:
  sbatch --export=ALL,SHEETS="11" slurms/mobile_robotics.sh
The course map (map.txt, not in this repository) gives numbers only. The figures show synthetic maps: the course data has no license.
Outputs: no suffix for the full run of our solution, "_quick" for --quick, "_exercise" for your exercise.py.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402
from fundamentals.tsdf_mapping.esdf import cost_map  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import ndimage  # noqa: E402

COURSE_FACTORS = (0.0, 1.0, 2.0, 5.0, 10.0)
SYNTH_FACTORS = (0.0, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
W_FAST = (1.5, 0.5, 1.0, 1.0)          # alpha (vel), beta (nf), gamma (dnf), delta (goal)
W_CAREFUL = (0.6, 0.5, 1.0, 1.0)
ALPHAS = (0.3, 0.6, 0.9, 1.2, 1.5, 1.8)
CSPACE = {"robot_radius": 1.0, "inflation_radius": 4.0, "scaling": 1.0}   # cells
START_GOAL_CLEARANCE = 2.0     # cells: start and goal stay valid in the C-space map

_MODULES: dict = {}


def module(target: str):
    if target not in _MODULES:
        _MODULES[target] = course.load(HERE, target)
    return _MODULES[target]


def run_jobs(fn, jobs, workers: int):
    if workers <= 1:
        return [fn(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, jobs, chunksize=1))


def cspace_map(occ: np.ndarray) -> np.ndarray:
    """C-space map with fundamentals/tsdf_mapping/esdf.py cost_map: lethal cells become obstacles, the rest pay extra."""
    cost = cost_map(ndimage.distance_transform_edt(occ < 0.5), **CSPACE).astype(float)
    return np.where(cost >= 254, 1.0, np.maximum(occ, 0.45 * cost / 253.0))


def path_stats(m, h, occ_raw: np.ndarray, result) -> dict:
    """Cost on the raw map, length, minimum clearance (cells) and raw obstacle cells on the path."""
    if not result.found:
        return {"found": False}
    clear = h.clearance(occ_raw)
    cells = np.array(result.path)
    return {"found": True, "expanded": result.expanded, "length": h.path_length(result.path),
            "cost_on_raw_map": h.path_cost(result.path, occ_raw, m.get_edge_cost),
            "min_clearance_cells": float(clear[cells[:, 0], cells[:, 1]].min()),
            "cells_with_clearance_at_most_1": int(np.sum(clear[cells[:, 0], cells[:, 1]] <= 1.0)),
            "raw_obstacle_cells_on_path": int(np.sum(occ_raw[cells[:, 0], cells[:, 1]] >= 0.5))}


# ------------------------------------------------------------------------------------------ workers


def synthetic_job(job):
    target, seed = job
    m = module(target)
    h = m.helpers
    occ = h.synthetic_map(seed)
    start, goal = h.random_start_goal(occ, np.random.default_rng(seed), min_clearance=START_GOAL_CLEARANCE)
    row = {"seed": seed}
    for factor in SYNTH_FACTORS:
        r = m.plan_path(occ, start, goal, factor)
        row[str(factor)] = [r.expanded, h.path_cost(r.path, occ, m.get_edge_cost), r.g_goal]
    octile = h.search(occ, start, goal, m.update_step, h.octile, 1.0)
    row["octile"] = [octile.expanded, h.path_cost(octile.path, occ, m.get_edge_cost)]
    for name, grid in (("convolved", np.maximum(occ, m.convolve_map(occ, runs=2))), ("cspace", cspace_map(occ))):
        row[name] = path_stats(m, h, occ, m.plan_path(grid, start, goal, 1.0))
    row["raw"] = path_stats(m, h, occ, m.plan_path(occ, start, goal, 1.0))
    return row


def dwa_job(job):
    target, world_name, weights, seed, max_time = job
    m = module(target)
    h = m.helpers
    world, start = {"room": h.room_world, "tjunction": h.t_junction_world}[world_name]()
    v0 = 0.0 if world_name == "room" else 1.0
    if seed is not None:
        rng = np.random.default_rng(seed)
        start = start + np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.1, 0.1), math.radians(rng.uniform(-10, 10))])
    t0 = time.perf_counter()
    run = h.simulate_dwa(world, start, h.RobotParams(), weights, m.dynamic_window, m.admissible, m.nf_terms,
                         v0=v0, max_time=max_time)
    run["cpu_s"] = time.perf_counter() - t0
    return world_name, tuple(weights), seed, run


# ------------------------------------------------------------------------------------------ studies


def course_map_study(m, h) -> dict | None:
    if not course.have_private():
        return None
    occ = h.load_course_map()
    start, goal = h.COURSE_START, h.COURSE_GOAL
    out = {"shape": list(occ.shape), "start": list(start), "goal": list(goal),
           "fraction_obstacle": float(np.mean(occ >= 0.5)), "fraction_exactly_0.5": float(np.mean(occ == 0.5))}
    optimum = None
    for factor in COURSE_FACTORS:
        t0 = time.perf_counter()
        r = m.plan_path(occ, start, goal, factor)
        seconds = time.perf_counter() - t0
        cost = h.path_cost(r.path, occ, m.get_edge_cost)
        optimum = cost if factor == 0.0 else optimum
        out[f"factor_{factor:g}"] = {"expanded": r.expanded, "g_goal": r.g_goal, "path_cost": cost,
                                     "path_length": h.path_length(r.path), "cells_on_path": len(r.path),
                                     "cost_ratio": cost / optimum, "within_bound": bool(cost <= max(factor, 1.0) * optimum + 1e-9),
                                     "ms": 1000 * seconds}
    octile = h.search(occ, start, goal, m.update_step, h.octile, 1.0)
    out["octile_factor_1"] = {"expanded": octile.expanded, "path_cost": h.path_cost(octile.path, occ, m.get_edge_cost)}
    blurred = m.convolve_map(occ, runs=2)
    out["convolution_2_runs"] = {"obstacle_cells_before": int(np.sum(occ >= 0.5)),
                                 "obstacle_cells_opened": int(np.sum((occ >= 0.5) & (blurred < 0.5))),
                                 "free_cells_closed": int(np.sum((occ < 0.5) & (blurred >= 0.5)))}
    for name, grid in (("raw", occ), ("convolved_plain", blurred), ("convolved_max", np.maximum(occ, blurred)),
                       ("cspace", cspace_map(occ))):
        out[f"plan_{name}"] = path_stats(m, h, occ, m.plan_path(grid, start, goal, 1.0))
    return out


def summarize_synthetic(rows) -> dict:
    out = {"maps": len(rows)}
    dij = np.array([r["0.0"][0] for r in rows], float)
    opt = np.array([r["1.0"][1] for r in rows], float)
    for factor in SYNTH_FACTORS:
        exp_ = np.array([r[str(factor)][0] for r in rows], float)
        cost = np.array([r[str(factor)][1] for r in rows], float)
        ratio = cost / opt
        out[f"factor_{factor:g}"] = {
            "median_expanded": float(np.median(exp_)), "median_expanded_vs_dijkstra": float(np.median(exp_ / dij)),
            "q25_expanded_vs_dijkstra": float(np.quantile(exp_ / dij, 0.25)),
            "q75_expanded_vs_dijkstra": float(np.quantile(exp_ / dij, 0.75)),
            "median_cost_ratio": float(np.median(ratio)), "max_cost_ratio": float(np.max(ratio)),
            "fraction_optimal": float(np.mean(ratio <= 1 + 1e-9)),
            "bound_violations": int(np.sum(ratio > max(factor, 1.0) + 1e-9))}
    octile = np.array([r["octile"][0] for r in rows], float)
    euclid = np.array([r["1.0"][0] for r in rows], float)
    out["octile_vs_euclidean_median_expanded_ratio"] = float(np.median(octile / euclid))
    out["octile_cost_equals_optimum"] = bool(np.allclose([r["octile"][1] for r in rows], opt))
    for name in ("raw", "convolved", "cspace"):
        found = [r[name] for r in rows if r[name]["found"]]
        out[f"plan_{name}"] = {"found": len(found),
                               "median_length": float(np.median([f["length"] for f in found])),
                               "median_cost_on_raw_map": float(np.median([f["cost_on_raw_map"] for f in found])),
                               "median_min_clearance_cells": float(np.median([f["min_clearance_cells"] for f in found])),
                               "maps_with_clearance_at_most_1": int(sum(f["min_clearance_cells"] <= 1.0 for f in found))}
    return out


# -------------------------------------------------------------------------------------------- plots


def plot_inflation(m, h, path) -> None:
    occ = h.synthetic_map(0)
    start, goal = h.random_start_goal(occ, np.random.default_rng(0), min_clearance=START_GOAL_CLEARANCE)
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    for ax, factor in zip(axes, COURSE_FACTORS):
        r = m.plan_path(occ, start, goal, factor)
        h.show_map(ax, occ)
        ex = np.argwhere(r.closed)
        ax.scatter(ex[:, 0], ex[:, 1], s=3, color=h.SERIES[3], label="expanded")
        p = np.array(r.path)
        ax.plot(p[:, 0], p[:, 1], color=h.SERIES[0], lw=1.8, label="path")
        ax.plot(*start, "o", color=h.SERIES[5], ms=7)
        ax.plot(*goal, "*", color=h.SERIES[7], ms=10)
        name = "Dijkstra" if factor == 0 else f"A*, h x {factor:g}"
        ax.set_title(f"{name}\n{r.expanded} expanded, cost {h.path_cost(r.path, occ, m.get_edge_cost):.1f}", fontsize=10)
    axes[0].legend(fontsize=8, loc="lower left", markerscale=2)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_inflation_stats(h, synth: dict, path) -> None:
    factors = [f for f in SYNTH_FACTORS if f > 0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    med = [synth[f"factor_{f:g}"]["median_expanded_vs_dijkstra"] for f in factors]
    lo = [synth[f"factor_{f:g}"]["q25_expanded_vs_dijkstra"] for f in factors]
    hi = [synth[f"factor_{f:g}"]["q75_expanded_vs_dijkstra"] for f in factors]
    axes[0].fill_between(factors, lo, hi, color=h.SERIES[0], alpha=0.15, lw=0)
    axes[0].plot(factors, med, marker="o", ms=6, lw=1.8, color=h.SERIES[0], label="median, 25-75 %")
    axes[0].set_ylabel("expanded cells / Dijkstra's")
    axes[0].set_title(f"Search effort ({synth['maps']} maps)")
    axes[1].plot(factors, factors, ls="--", lw=1.4, color="0.5", label="bound: factor")
    axes[1].plot(factors, [synth[f"factor_{f:g}"]["max_cost_ratio"] for f in factors], marker="s", ms=6, lw=1.8,
                 color=h.SERIES[1], label="worst map")
    axes[1].plot(factors, [synth[f"factor_{f:g}"]["median_cost_ratio"] for f in factors], marker="o", ms=6, lw=1.8,
                 color=h.SERIES[0], label="median")
    axes[1].set_ylabel("path cost / optimal cost")
    axes[1].set_yscale("log")
    axes[1].set_title("Path quality and the bound of weighted A*")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(factors)
        ax.set_xticklabels([f"{f:g}" for f in factors])
        ax.set_xlabel("heuristic factor")
        h.style_axes(ax)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_convolution(m, h, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.3]})
    cells = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    after = m.convolve_map(cells, runs=2)
    x = np.arange(len(cells))
    axes[0].bar(x - 0.2, cells, width=0.38, color=h.SERIES[0], label="before")
    axes[0].bar(x + 0.2, after, width=0.38, color=h.SERIES[1], label="after 2 runs")
    for xi, v in zip(x, after):
        axes[0].text(xi + 0.2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"c{i}" for i in x])
    axes[0].set_ylabel("P(occupied)")
    axes[0].set_title("Deck p44 example with the p45 rule")
    h.style_axes(axes[0])
    axes[0].legend(fontsize=8)
    occ = h.synthetic_map(3)
    start, goal = h.random_start_goal(occ, np.random.default_rng(3), min_clearance=START_GOAL_CLEARANCE)
    h.show_map(axes[1], occ)
    for i, (name, grid) in enumerate((("raw map", occ), ("convolved (max with raw)", np.maximum(occ, m.convolve_map(occ, 2))),
                                      ("C-space, esdf.cost_map", cspace_map(occ)))):
        r = m.plan_path(grid, start, goal, 1.0)
        if r.found:
            p = np.array(r.path)
            clear = h.clearance(occ)[p[:, 0], p[:, 1]].min()
            axes[1].plot(p[:, 0], p[:, 1], lw=1.8, color=h.SERIES[i], label=f"{name}: min clearance {clear:.1f} cells")
    axes[1].set_title("A* on a synthetic map")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_dwa(h, runs: dict, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.0, 1.4, 1.4]})
    for ax, (key, title) in zip(axes, (("room_fast", "Room, W_fast"), ("tjunction_fast", "T-junction, W_fast"),
                                       ("tjunction_careful", "T-junction, W_careful"))):
        world = (h.room_world if key.startswith("room") else h.t_junction_world)()[0]
        run = runs[key]
        nx, ny = world.occupied.shape
        ax.imshow(world.occupied.T, cmap="gray_r", origin="lower", extent=(0, nx * world.resolution, 0, ny * world.resolution),
                  vmin=0, vmax=1.6)
        tr = run["trajectory"]
        sc = ax.scatter(tr[:, 0], tr[:, 1], c=run["speeds"], cmap="viridis", s=6, vmin=0, vmax=1.0)
        ax.plot(*tr[0, :2], "o", color=h.SERIES[5], ms=7)
        ax.plot(*world.goal, "*", color=h.SERIES[7], ms=12)
        ax.set_title(f"{title}\n{run['outcome']} after {run['time']:.1f} s, {run['path_length']:.1f} m driven", fontsize=10)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    fig.colorbar(sc, ax=axes, shrink=0.8, label="speed v (m/s)")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_dwa_alpha(h, sweep: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, world in enumerate(("room", "tjunction")):
        ok = np.array([sweep[world][f"{a:g}"]["goal"] for a in ALPHAS])
        n = np.array([sweep[world][f"{a:g}"]["n"] for a in ALPHAS])
        lo, hi = zip(*(wilson(int(a), int(b)) for a, b in zip(ok, n)))
        ax.fill_between(ALPHAS, lo, hi, color=h.SERIES[i], alpha=0.15, lw=0)
        ax.plot(ALPHAS, ok / n, marker="o", ms=6, lw=1.8, color=h.SERIES[i], label="room" if world == "room" else "T-junction")
    ax.set_xlabel("velocity weight alpha (beta 0.5, gamma 1.0, delta 1.0)")
    ax.set_ylabel("goal reached within 40 s")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("DWA: the velocity weight against the T-junction (95 % intervals)")
    h.style_axes(ax)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


# --------------------------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    parser.add_argument("--quick", action="store_true", help="few maps, no DWA sweep")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes")
    args = parser.parse_args()
    target = course.target_name(args.target)
    m = module(target)
    h = m.helpers
    out = course.figures_dir(HERE)
    suffix = "_exercise" if target == "exercise" else ("_quick" if args.quick else "")
    t_start = time.perf_counter()
    n_maps, n_jitter = (20, 0) if args.quick else (200, 8)

    results = {"target": target, "quick": args.quick, "workers": args.workers,
               "edge_cost": {"obstacle_threshold": m.OBSTACLE_THRESHOLD, "occupancy_weight": m.OCCUPANCY_WEIGHT},
               "cspace": CSPACE, "start_goal_clearance_cells": START_GOAL_CLEARANCE,
               "dwa": {"params": vars(h.RobotParams()), "W_fast": W_FAST, "W_careful": W_CAREFUL}}
    results["course_map"] = course_map_study(m, h)
    rows = run_jobs(synthetic_job, [(target, seed) for seed in range(n_maps)], args.workers)
    results["synthetic"] = {"shape": [60, 60], **summarize_synthetic(rows)}
    results["convolution_deck_example"] = {"before": [1, 1, 0, 0, 0, 0],
                                           "after_2_runs": m.convolve_map(np.array([1.0, 1, 0, 0, 0, 0]), 2).tolist()}

    jobs = [(target, "room", W_FAST, None, 40.0), (target, "tjunction", W_FAST, None, 40.0),
            (target, "tjunction", W_CAREFUL, None, 40.0)]
    jobs += [(target, world, (a, 0.5, 1.0, 1.0), seed, 40.0) for world in ("room", "tjunction") for a in ALPHAS
             for seed in range(n_jitter)]
    dwa_rows = run_jobs(dwa_job, jobs, args.workers)
    showcase = {"room_fast": dwa_rows[0][3], "tjunction_fast": dwa_rows[1][3], "tjunction_careful": dwa_rows[2][3]}
    results["dwa"]["showcase"] = {k: {key: run[key] for key in ("outcome", "time", "path_length", "min_clearance",
                                                               "final_distance_to_goal", "cpu_s")}
                                  for k, run in showcase.items()}
    if n_jitter:
        sweep = {}
        for world, weights, seed, run in dwa_rows[3:]:
            cell = sweep.setdefault(world, {}).setdefault(f"{weights[0]:g}", {"goal": 0, "timeout": 0, "collision": 0,
                                                                                "n": 0, "times_to_goal": []})
            cell[run["outcome"]] += 1
            cell["n"] += 1
            if run["outcome"] == "goal":
                cell["times_to_goal"].append(run["time"])
        for world in sweep.values():
            for cell in world.values():
                cell["median_time_to_goal"] = float(np.median(cell["times_to_goal"])) if cell["times_to_goal"] else None
                del cell["times_to_goal"]
        results["dwa"]["alpha_sweep"] = {"alphas": ALPHAS, "start_jitter_seeds": n_jitter, **sweep}
    results["runtime_s"] = time.perf_counter() - t_start

    plot_inflation(m, h, out / f"sheet11_inflation{suffix}.png")
    plot_inflation_stats(h, results["synthetic"], out / f"sheet11_inflation_stats{suffix}.png")
    plot_convolution(m, h, out / f"sheet11_convolution{suffix}.png")
    plot_dwa(h, showcase, out / f"sheet11_dwa{suffix}.png")
    if n_jitter:
        plot_dwa_alpha(h, results["dwa"]["alpha_sweep"], out / f"sheet11_dwa_alpha{suffix}.png")
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")

    if results["course_map"]:
        for factor in COURSE_FACTORS:
            row = results["course_map"][f"factor_{factor:g}"]
            print(f"map.txt factor {factor:4g}: expanded {row['expanded']:4d}, path cost {row['path_cost']:.3f}, "
                  f"ratio {row['cost_ratio']:.3f}, length {row['path_length']:.2f}")
    for factor in SYNTH_FACTORS:
        row = results["synthetic"][f"factor_{factor:g}"]
        print(f"synthetic factor {factor:4g}: expanded/Dijkstra {row['median_expanded_vs_dijkstra']:.2f}, "
              f"cost ratio median {row['median_cost_ratio']:.3f} max {row['max_cost_ratio']:.3f}, "
              f"bound violations {row['bound_violations']}")
    for key, run in results["dwa"]["showcase"].items():
        print(f"DWA {key}: {run['outcome']} after {run['time']:.1f} s, {run['path_length']:.1f} m")
    print(f"runtime {results['runtime_s']:.0f} s. Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
