"""Sheet 08: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet08_mapping/run.py                     # our solution
  pixi run --frozen -e pora python mobile_robotics/sheet08_mapping/run.py --target exercise   # your exercise.py

Parts:
  1. Ex 1: the counting model for every candidate of the last reading.
  2. Ex 2: the 1D map of the sheet, with the sheet text (cell_size 0) and with the official code (cell_size 10).
  3. Ex 3: the map for 1000 random orders of the readings, without and with clamping of the log odds.
  4. Ex 4 (ours): a 2D map of a simulated room from 80 known poses; the order of the scans reversed;
     the same scans in OccupancyGrid2D of isaac-sim/lime_lab/mapping.py (clamps to [-3, 4]).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402

PERMUTATIONS = 1000
CLAMP = (-3.0, 4.0)     # the clamp range of OccupancyGrid2D in isaac-sim/lime_lab/mapping.py


def counting_part(m, h) -> dict:
    n = h.COUNTING_CELLS
    rows = {str(z): [None if np.isnan(v) else float(v) for v in m.counting_beliefs(list(h.COUNTING_FIRST_READINGS) + [z], n)]
            for z in range(n + 1)}
    first = m.counting_beliefs(h.COUNTING_FIRST_READINGS, n)
    return {"after_three": [float(v) for v in first], "candidates": rows,
            "target": [float(v) for v in h.COUNTING_BELIEFS],
            "answer": m.find_last_reading(h.COUNTING_BELIEFS, h.COUNTING_FIRST_READINGS, n)}


def map_1d_part(m, h) -> tuple[dict, dict]:
    out, curves = {}, {}
    for name, cs, label in (("sheet_text", 0.0, "sheet text: a cell is the point c (cell_size 0)"),
                            ("official_code", 10.0, "official code: the cell that holds the reading is occupied (cell_size 10)")):
        log_odds = m.occupancy_grid_mapping_1d(h.CELLS_CM, h.READINGS_CM, cell_size=cs)
        p = m.logodds_to_prob(log_odds)
        out[name] = {"cell_size": cs, "logodds": [float(v) for v in log_odds], "prob": [float(v) for v in p]}
        curves[label] = p
    a, b = np.array(out["sheet_text"]["prob"]), np.array(out["official_code"]["prob"])
    out["cells_cm"] = [float(c) for c in h.CELLS_CM]
    out["cells_that_differ"] = [float(c) for c in h.CELLS_CM[np.abs(a - b) > 1e-9]]
    return out, curves


def order_part(m, h, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    cells, z = h.CELLS_CM, h.READINGS_CM
    ref = m.occupancy_grid_mapping_1d(cells, z)
    P = np.array([m.inverse_sensor_model_1d(cells, zi) for zi in z])
    closed = m.logodds_closed_form(P)

    def clamped(readings):
        log_odds = np.zeros(len(cells))
        for zi in readings:
            p = m.inverse_sensor_model_1d(cells, zi)
            u = ~np.isnan(p)
            log_odds[u] = np.clip(log_odds[u] + m.prob_to_logodds(p[u]), *CLAMP)
        return log_odds

    ref_c = clamped(z)
    worst, worst_c, flips = 0.0, 0.0, 0
    for _ in range(PERMUTATIONS):
        perm = rng.permutation(len(z))
        worst = max(worst, float(np.abs(m.occupancy_grid_mapping_1d(cells, z[perm]) - ref).max()))
        lc = clamped(z[perm])
        worst_c = max(worst_c, float(np.abs(lc - ref_c).max()))
        flips += int(np.any(np.sign(lc) != np.sign(ref_c)))
    return {"permutations": PERMUTATIONS, "seed": seed, "closed_form_vs_recursive": float(np.abs(closed - ref).max()),
            "max_abs_diff_plain": worst, "clamp": list(CLAMP), "max_abs_diff_clamped": worst_c,
            "orders_with_a_class_flip_clamped": flips}


def map_2d_part(m, h, seed: int = 1) -> tuple[dict, tuple]:
    geo = h.GridGeometry.from_bounds(-0.5, 6.5, -0.5, 5.5, 0.05)
    segs = h.room_segments()
    poses = h.loop_poses(80)
    angles = np.linspace(-np.pi, np.pi, h.LASER_BEAMS, endpoint=False)
    rng = np.random.default_rng(seed)
    scans = [h.simulate_scan(p, segs, angles, h.LASER_MAX_RANGE, noise_std=0.01, rng=rng) for p in poses]
    truth = h.truth_occupancy(geo, segs)

    def ours(order):
        L = h.empty_logodds(geo)
        t0 = time.perf_counter()
        for k in order:
            L = m.integrate_scan(L, geo, poses[k], scans[k], angles, h.LASER_MAX_RANGE)
        return L, time.perf_counter() - t0

    fwd, t_ours = ours(range(len(poses)))
    rev, _ = ours(range(len(poses))[::-1])
    result = {"grid_shape": list(geo.shape), "resolution": geo.resolution, "poses": len(poses), "beams": h.LASER_BEAMS,
              "max_range": h.LASER_MAX_RANGE, "noise_std": 0.01, "seed": seed,
              "ours": {**h.map_scores(fwd, truth), "ms_per_scan": 1e3 * t_ours / len(poses),
                       "max_abs_diff_reversed_order": float(np.abs(fwd - rev).max())}}
    lime_prob = None
    try:
        isaac = str(HERE.parents[1] / "isaac-sim")
        if isaac not in sys.path:
            sys.path.insert(0, isaac)
        from lime_lab.mapping import OccupancyGrid2D

        # That grid reads a beam without return as inf (sanitize_lidar_scan keeps a range equal to the maximum as a hit).
        lime_scans = [np.where(s >= h.LASER_MAX_RANGE, np.inf, s) for s in scans]

        def lime(order):
            g = OccupancyGrid2D(x_bounds=(-0.5, 6.5), y_bounds=(-0.5, 5.5), resolution=0.05)
            t0 = time.perf_counter()
            for k in order:
                g.integrate_scan(poses[k], lime_scans[k], angles, apply_scan_fix=True, max_range=h.LASER_MAX_RANGE)
            return g.log_odds.astype(float), time.perf_counter() - t0

        lf, t_lime = lime(range(len(poses)))
        lr, _ = lime(range(len(poses))[::-1])
        d = np.abs(lf - lr)
        result["lime_lab"] = {**h.map_scores(lf, truth), "ms_per_scan": 1e3 * t_lime / len(poses),
                              "max_abs_diff_reversed_order": float(d.max()), "cells_changed_reversed": int((d > 1e-6).sum()),
                              "class_flips_reversed": int((np.sign(lf) != np.sign(lr)).sum())}
        lime_prob = m.logodds_to_prob(lf)
    except Exception as exc:  # the comparison is optional
        result["lime_lab"] = {"error": repr(exc)}
    panels = [("truth: wall cells", truth.astype(float)), ("ours: integrate_scan, no clamping", m.logodds_to_prob(fwd))]
    if lime_prob is not None:
        panels.append(("isaac-sim/lime_lab OccupancyGrid2D, clamped to [-3, 4]", lime_prob))
    return result, (geo, panels, segs, poses)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    args = parser.parse_args()
    m = course.load(HERE, args.target)
    h = m.helpers
    out = course.figures_dir(HERE)
    suffix = "" if course.target_name(args.target) == "solution" else "_exercise"

    results = {"target": course.target_name(args.target)}
    results["counting"] = c = counting_part(m, h)
    print(f"Ex 1: beliefs after z = 1, 2, 3: {np.round(c['after_three'], 3).tolist()}; last reading z_t3 = {c['answer']}")
    results["map_1d"], curves = map_1d_part(m, h)
    h.plot_1d(out / f"sheet08_map_1d{suffix}.png", h.CELLS_CM, curves, h.READINGS_CM,
              title="Ex 2: occupancy after the 10 readings (prior 0.5)")
    print(f"Ex 2: the two cell conventions differ at the cells {results['map_1d']['cells_that_differ']} cm")
    results["order"] = o = order_part(m, h)
    print(f"Ex 3: {o['permutations']} orders: max |l - l_ref| = {o['max_abs_diff_plain']:.1e} (plain sum), "
          f"{o['max_abs_diff_clamped']:.3f} with clamping to {o['clamp']}")
    results["map_2d"], (geo, panels, segs, poses) = map_2d_part(m, h)
    h.plot_2d(out / f"sheet08_map_2d{suffix}.png", geo, panels, segs, poses)
    r = results["map_2d"]["ours"]
    print(f"Ex 4: 2D map: occupied precision {r['occupied_precision']:.3f}, wall recall {r['wall_recall']:.3f}, "
          f"{r['ms_per_scan']:.1f} ms per scan, reversed order max diff {r['max_abs_diff_reversed_order']:.1e}")
    if "error" not in results["map_2d"]["lime_lab"]:
        lr = results["map_2d"]["lime_lab"]
        print(f"      lime_lab grid: reversed order max diff {lr['max_abs_diff_reversed_order']:.2f}, "
              f"{lr['class_flips_reversed']} cells change sign")
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
