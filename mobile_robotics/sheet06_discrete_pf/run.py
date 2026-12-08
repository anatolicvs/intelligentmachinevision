"""Sheet 06: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet06_discrete_pf/run.py                     # our solution
  pixi run --frozen -e pora python mobile_robotics/sheet06_discrete_pf/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pora python mobile_robotics/sheet06_discrete_pf/run.py --quick --workers 8
The study runs the particle filter 30 times per row (about 3 CPU minutes). Without the private course copy,
the rows of the course data are skipped; the simulated rows still run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402

import numpy as np  # noqa: E402

SUCCESS_RANGE_RMS = 0.3  # course data: converged if the range residuals of the last 50 steps have RMS < 0.3 m
SUCCESS_POS_ERR = 0.5  # simulated data: converged if the position error stays < 0.5 m over the last 50 steps


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95 % Wilson interval of a success rate k / n."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, c - w), min(1.0, c + w)]


def rms(a) -> float:
    return float(np.sqrt(np.mean(np.square(a))))


def job(task: tuple) -> dict:
    """One filter run. Each process loads the modules itself (module objects do not pickle)."""
    target, kind, n, seed, mode = task
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    data = h.load_course() if kind == "course" else h.simulate(seed)
    start = None if mode == "global" else ((0.0, 0.0, 0.0) if kind == "course" else data.truth[0])
    r = h.run_particle_filter(m, data, n, seed, start_pose=start)
    est, T = r["estimates"], len(data.steps)
    rr, rb = h.residuals(est, data, T - 49)
    row = {"kind": kind, "n": n, "seed": seed, "mode": mode, "seconds": r["seconds"], "final": est[-1].tolist(),
           "range_rms_last50": rms(rr), "bearing_rms_last50": rms(rb), "steps": T}
    if kind == "course":
        dead = h.dead_reckoning(data.steps)
        row["dist_to_odometry_after_step_50"] = float(np.mean(np.hypot(*(est[50:, :2] - dead[50:, :2]).T)))
        row["success"] = row["range_rms_last50"] < SUCCESS_RANGE_RMS
    else:
        pos, head = h.errors(est, data.truth)
        row["success"] = bool(np.all(pos[-50:] < SUCCESS_POS_ERR))
        row["rmse_last50"] = rms(pos[-50:])
        row["heading_rmse_last50_deg"] = math.degrees(rms(head[-50:]))
        row["converged_at"] = h.converged_at(pos, SUCCESS_POS_ERR)
        row["pos_err"] = pos.tolist()
    return row


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["success"]]
    out = {"runs": len(rows), "successes": len(ok), "success_rate": len(ok) / len(rows),
           "success_ci95": wilson(len(ok), len(rows)), "seconds_per_run": float(np.mean([r["seconds"] for r in rows]))}
    if ok:
        fin = np.array([r["final"] for r in ok])
        out["final_pose_mean"] = fin.mean(axis=0).tolist()
        out["final_pose_std"] = fin.std(axis=0, ddof=1).tolist() if len(ok) > 1 else [0.0, 0.0, 0.0]
        out["range_rms_last50_median"] = float(np.median([r["range_rms_last50"] for r in ok]))
        out["bearing_rms_last50_median"] = float(np.median([r["bearing_rms_last50"] for r in ok]))
        if rows[0]["kind"] == "course":
            out["dist_to_odometry_median"] = float(np.median([r["dist_to_odometry_after_step_50"] for r in ok]))
        else:
            e = np.array([r["rmse_last50"] for r in ok])
            out["rmse_last50_median"] = float(np.median(e))
            out["rmse_last50_p10_p90"] = [float(np.percentile(e, 10)), float(np.percentile(e, 90))]
            out["heading_rmse_last50_deg_median"] = float(np.median([r["heading_rmse_last50_deg"] for r in ok]))
            out["converged_at_median"] = float(np.median([r["converged_at"] for r in ok]))
    bad = [r for r in rows if not r["success"]]
    if bad and rows[0]["kind"] == "course":
        out["failed_range_rms_last50_min"] = float(min(r["range_rms_last50"] for r in bad))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    parser.add_argument("--seeds", type=int, default=30, help="filter runs per row")
    parser.add_argument("--quick", action="store_true", help="5 seeds per row; writes to figures/quick/")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE)
    if args.quick:  # a quick run must not replace the numbers that README.md cites
        out = out / "quick"
        out.mkdir(exist_ok=True)
    suffix = "" if target == "solution" else "_exercise"
    seeds = list(range(5 if args.quick else args.seeds))

    # Ex 1: the discrete Bayes filter
    beliefs = m.run_discrete_filter(m.COMMANDS, m.N_CELLS, m.START_CELL)
    h.plot_discrete(beliefs, m.COMMANDS, out / f"sheet06_discrete{suffix}.png")
    cells = np.arange(m.N_CELLS)
    ex1 = {"final_belief": beliefs[-1].tolist(), "after_9_forward": beliefs[9].tolist(),
           "after_11_commands": beliefs[-2].tolist(), "sums": beliefs.sum(axis=1).tolist(),
           "final_mode_index": int(np.argmax(beliefs[-1])), "final_mean_index": float(cells @ beliefs[-1]),
           "after_9_mode_index": int(np.argmax(beliefs[9])), "after_9_mean_index": float(cells @ beliefs[9]),
           "after_9_mass_last_cell": float(beliefs[9][-1])}

    # Ex 2: the particle filter, on the course data (private) and on simulated data with ground truth
    have = h.have_course_data()
    tasks = [(target, "sim", n, s, "global") for n in (300, 1000, 3000) for s in seeds]
    tasks += [(target, "sim", 1000, s, "tracking") for s in seeds]
    if have:
        tasks += [(target, "course", n, s, "global") for n in (300, 1000, 3000) for s in seeds]
        tasks += [(target, "course", 1000, s, "tracking") for s in seeds]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(job, tasks, chunksize=2))
    else:
        rows = [job(t) for t in tasks]
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(f"{r['kind']}_{r['mode']}_N{r['n']}", []).append(r)
    ex2 = {k: summarize(v) for k, v in groups.items()}

    curves = {}
    for n in (300, 1000, 3000):
        errs = [r["pos_err"] for r in groups[f"sim_global_N{n}"]]
        tlen = min(len(e) for e in errs)  # the simulated runs have 321 to 326 steps
        curves[n] = np.array([e[:tlen] for e in errs])
    ok_seed = next((r["seed"] for r in groups["sim_global_N1000"] if r["success"]), 0)
    sim0 = h.simulate(ok_seed)
    run0 = h.run_particle_filter(m, sim0, 1000, ok_seed)
    h.plot_pf_synthetic(curves, (sim0, run0["estimates"]), f"one converged run (seed {ok_seed}, 1000 particles)",
                        out / f"sheet06_pf_simulated{suffix}.png")
    if have:
        data = h.load_course()
        course_rows = groups["course_global_N1000"]
        good = next((r["seed"] for r in course_rows if r["success"]), None)
        bad = next((r["seed"] for r in course_rows if not r["success"]), None)
        shown = []
        for label, s in [("converged", good), ("locked on a wrong place", bad)]:
            if s is not None:
                run = h.run_particle_filter(m, data, 1000, s, snapshot_steps=(0, 1, 10, 50))
                shown.append((f"seed {s}: {label}", run))
        h.plot_pf_course(data, shown, h.dead_reckoning(data.steps), out / f"sheet06_pf_course{suffix}.png")
        dead = h.dead_reckoning(data.steps)
        ex2["course_facts"] = {"steps": len(data.steps), "readings": int(sum(s.ids.size for s in data.steps)),
                               "landmarks": len(data.landmarks), "odometry_end_from_origin": dead[-1].tolist(),
                               "figure_seeds": {"converged": good, "failed": bad}}
    ex2["simulated_facts"] = {"steps_min_max": [min(r["steps"] for r in rows if r["kind"] == "sim"),
                                                max(r["steps"] for r in rows if r["kind"] == "sim")],
                              "figure_seed": ok_seed}

    results = {"target": target, "seeds_per_row": len(seeds), "success_rule": {
        "course_range_rms_last50_below_m": SUCCESS_RANGE_RMS, "simulated_pos_err_last50_below_m": SUCCESS_POS_ERR},
        "ex1": ex1, "ex2": ex2}
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"Ex 1: final belief: mode at index {ex1['final_mode_index']}, mean index {ex1['final_mean_index']:.3f}, "
          f"sum {beliefs[-1].sum():.12f}")
    for k, v in sorted(ex2.items()):
        if "runs" in v:
            print(f"Ex 2: {k:22s} success {v['successes']:2d}/{v['runs']} "
                  f"(CI {v['success_ci95'][0]:.2f}-{v['success_ci95'][1]:.2f}), {v['seconds_per_run']:.2f} s per run")
    print(f"Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
