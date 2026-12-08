"""Sheet 04: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet04_sampling_motion/run.py                     # our solution
  pixi run --frozen -e pora python mobile_robotics/sheet04_sampling_motion/run.py --target exercise   # your exercise.py
The timing table depends on the machine. results.json records the host and the CPU model.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from fundamentals.mcl import sampling as mcl_sampling  # noqa: E402


def sampler_study(m, n: int, seeds: list[int], n_tail: int) -> tuple[dict, dict, dict]:
    """Mean, variance, excess kurtosis, KS p-value, largest |x| and the mass beyond 4 sigma, over seeds (mu 0, var 1)."""
    rows, first = {}, {}
    for name, f in m.SAMPLERS.items():
        per = {"mean": [], "var": [], "excess_kurtosis": [], "ks_p": [], "max_abs": []}
        beyond4, total = 0, 0
        for s in seeds:
            x = np.asarray(f(np.random.default_rng(s), 0.0, 1.0, n))
            if s == seeds[0]:
                first[name] = x
            per["mean"].append(float(x.mean()))
            per["var"].append(float(x.var()))
            per["excess_kurtosis"].append(float(stats.kurtosis(x)))
            per["ks_p"].append(float(stats.kstest(x, "norm").pvalue))
            per["max_abs"].append(float(np.abs(x).max()))
            beyond4 += int((np.abs(x) > 4.0).sum())
            total += x.size
        rows[name] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "min": float(np.min(v)),
                          "max": float(np.max(v))} for k, v in per.items()}
        rows[name]["mass_beyond_4_sigma"] = beyond4 / total
    rows["exact"] = {"normal_mass_beyond_4_sigma": float(2 * stats.norm.sf(4.0)),
                     "twelve_mass_beyond_4_sigma": float(2 * (1 - mcl_sampling.irwin_hall_cdf(10.0))),
                     "twelve_excess_kurtosis": -1.2 / 12, "rejection_acceptance": mcl_sampling.rejection_acceptance_rate(5.0),
                     "mass_beyond_5_sigma": float(2 * stats.norm.sf(5.0))}
    tails = {name: np.asarray(f(np.random.default_rng(1000), 0.0, 1.0, n_tail)) for name, f in m.SAMPLERS.items()}
    for name, x in tails.items():
        rows[name]["tail_draw"] = {"n": n_tail, "mass_beyond_4_sigma": float((np.abs(x) > 4.0).mean()),
                                   "max_abs": float(np.abs(x).max())}
    return rows, first, tails


def motion_study(m, h, seeds: list[int]) -> tuple[dict, dict]:
    """5000 samples per seed for the sheet alpha and the alpha of the official code; spread over seeds."""
    out, first = {}, {}
    for label, alpha in [("sheet", m.ALPHA_SHEET), ("official_code", h.ALPHA_OFFICIAL)]:
        mx, my, sx, sy = [], [], [], []
        for s in seeds:
            p = m.evaluate_motion_model(np.random.default_rng(s), m.X_SHEET, m.U_SHEET, alpha, m.N_SHEET)
            if s == seeds[0]:
                first[label] = p
            mx.append(p[:, 0].mean())
            my.append(p[:, 1].mean())
            sx.append(p[:, 0].std())
            sy.append(p[:, 1].std())
        exact = h.banana_moments(m.X_SHEET, m.U_SHEET, alpha)
        out[label] = {"alpha": list(alpha), "motion_std_rot1_trans_rot2": h.motion_std(m.U_SHEET, alpha).tolist(),
                      "mean_x": [float(np.mean(mx)), float(np.std(mx, ddof=1))],
                      "mean_y": [float(np.mean(my)), float(np.std(my, ddof=1))],
                      "std_x": [float(np.mean(sx)), float(np.std(sx, ddof=1))],
                      "std_y": [float(np.mean(sy)), float(np.std(sy, ddof=1))],
                      "exact_mean": exact["mean"].tolist(), "exact_std": exact["std"].tolist()}
    return out, first


def circle_study(m, h, n_arcs: int, seed: int) -> dict:
    """Ex 3 on random arcs: center from the poses against the center from (v, w); the slide p36 formula."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    thetas = list(rng.uniform(-math.pi, math.pi, n_arcs)) + [0.0, math.pi / 2, math.pi, -math.pi / 2]
    for th in thetas:
        x = np.array([*rng.uniform(-3, 3, 2), th])
        v, w = rng.uniform(0.1, 2.0), rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 2.0)
        dt = rng.uniform(0.1, 0.9) * math.pi / abs(w)
        nxt = h.arc_end_pose(x, v, w, dt)
        worst = max(worst, float(np.abs(m.circle_center_from_poses(x, nxt) - m.circle_center_from_velocities(x, v, w)).max()))
    right = np.array([0.0, 0.0, 0.3])  # a right turn: v = 1, w = -0.5, dt = 1
    nxt = h.arc_end_pose(right, 1.0, -0.5, 1.0)
    c = m.circle_center_from_poses(right, nxt)
    branch = np.array([math.cos(3.0), math.sin(3.0), 3.0 + math.pi / 2])  # center (0, 0), start angle 3.0 rad
    nxt2 = h.arc_end_pose(branch, 0.5, 0.5, 1.0)  # end angle 3.5 rad: atan2 jumps from +pi to -pi
    c2 = m.circle_center_from_poses(branch, nxt2)
    return {"n_arcs": len(thetas), "max_center_difference_m": worst,
            "right_turn_true_v_w": [1.0, -0.5], "right_turn_slide36_v_w": list(h.slide36_velocities(right, nxt, 1.0, c)),
            "right_turn_ours_v_w": list(h.velocities_from_poses(right, nxt, 1.0, c)),
            "branch_true_v_w": [0.5, 0.5], "branch_slide36_v_w": list(h.slide36_velocities(branch, nxt2, 1.0, c2)),
            "branch_ours_v_w": list(h.velocities_from_poses(branch, nxt2, 1.0, c2))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    parser.add_argument("--n", type=int, default=100_000, help="samples per sampler and seed")
    parser.add_argument("--seeds", type=int, default=10, help="seeds of the sampler study (the motion study uses 2x)")
    parser.add_argument("--quick", action="store_true", help="fewer samples and timing runs; writes to figures/quick/")
    args = parser.parse_args()
    m = course.load(HERE, args.target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE)
    if args.quick:  # a quick run must not replace the numbers that README.md cites
        out = out / "quick"
        out.mkdir(exist_ok=True)
    suffix = "" if course.target_name(args.target) == "solution" else "_exercise"
    n = 10_000 if args.quick else args.n
    seeds = list(range(3 if args.quick else args.seeds))

    samplers, first, tails = sampler_study(m, n, seeds, 100_000 if args.quick else 2_000_000)
    h.plot_samplers(first, tails, out / f"sheet04_samplers{suffix}.png")
    repeat = 3 if args.quick else 7
    timings = m.time_samplers(np.random.default_rng(0), n_calls=300 if args.quick else 2000,
                              n_vector=20_000 if args.quick else 200_000, repeat=repeat)
    mach = h.machine()
    h.plot_timing(timings, mach["cpu"], repeat, out / f"sheet04_timing{suffix}.png")
    motion, panels = motion_study(m, h, list(range(2 * len(seeds))))
    x_free = np.array([m.X_SHEET[0], m.X_SHEET[1] + m.U_SHEET[2]])
    h.plot_motion_samples([("sheet: alpha = (0.1, 0.1, 0.01, 0.01)", panels["sheet"]),
                           ("official code: alpha = (0.05, 0.05, 0.01, 0.01)", panels["official_code"])],
                          m.X_SHEET, x_free, out / f"sheet04_motion_samples{suffix}.png")
    circle = circle_study(m, h, 200 if args.quick else 2000, seed=4)
    x3 = np.array([1.0, 0.5, 0.3])
    x3n = h.arc_end_pose(x3, 1.0, 0.8, 2.0)
    h.plot_circle(x3, x3n, m.circle_center_from_velocities(x3, 1.0, 0.8), m.circle_center_from_poses(x3, x3n),
                  out / f"sheet04_circle{suffix}.png")

    results = {"target": course.target_name(args.target), "machine": mach, "n_per_seed": n, "seeds": len(seeds),
               "samplers": samplers, "timing_repeat": repeat, "timing": timings, "motion": motion, "circle": circle}
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"machine: {mach['host']}, {mach['cpu']}")
    for name, t in timings.items():
        print(f"{name:18s} {t['per_call_us']:8.2f} us per call   {t['vectorized_ns_per_sample']:8.1f} ns per sample (vectorized)")
    for label, r in motion.items():
        print(f"Ex 2c {label:13s} std x' {r['std_x'][0]:.4f} (exact {r['exact_std'][0]:.4f}), "
              f"std y' {r['std_y'][0]:.4f} (exact {r['exact_std'][1]:.4f})")
    print(f"Ex 3: largest center difference over {circle['n_arcs']} arcs: {circle['max_center_difference_m']:.2e} m")
    print(f"Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
