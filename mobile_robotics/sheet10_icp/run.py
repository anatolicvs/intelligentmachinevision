"""Sheet 10: run the tasks and the ICP studies; write figures/*.png and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet10_icp/run.py                     # full study, our solution
  pixi run --frozen -e pora python mobile_robotics/sheet10_icp/run.py --quick             # few seeds, under a minute
  pixi run --frozen -e pora python mobile_robotics/sheet10_icp/run.py --workers 8         # parallel processes
  pixi run --frozen -e pora python mobile_robotics/sheet10_icp/run.py --target exercise   # your exercise.py
The full study needs a few CPU minutes. On a Slurm cluster: tools/submit.sh --export=ALL,SHEETS="10" slurms/mobile_robotics.sh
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

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SUCCESS_M, SUCCESS_DEG = 0.05, 1.0          # a scan match succeeds below both errors
SHEET_SUCCESS_RMSE = 0.2                    # sheet sets: RMSE to the true partners, 3 x the noise floor
PAIR = {"max_step": 1.0, "max_turn_deg": 30.0}
VARIANTS = {
    "p2p": {"metric": "point_to_point", "rejection": "none"},
    "p2p_distance": {"metric": "point_to_point", "rejection": "distance"},
    "p2p_trimmed": {"metric": "point_to_point", "rejection": "trimmed"},
    "p2l": {"metric": "point_to_line", "rejection": "none"},
    "p2l_distance": {"metric": "point_to_line", "rejection": "distance"},
    "p2l_trimmed": {"metric": "point_to_line", "rejection": "trimmed"},
    "p2l_trimmed_uniform60": {"metric": "point_to_line", "rejection": "trimmed", "sampling": "uniform", "n_samples": 60},
    "p2l_trimmed_normal60": {"metric": "point_to_line", "rejection": "trimmed", "sampling": "normal_space", "n_samples": 60},
}
CORRIDOR = {
    "all": {},
    "uniform30": {"sampling": "uniform", "n_samples": 30},
    "normal_space30": {"sampling": "normal_space", "n_samples": 30},
}
CORRIDOR_ROT_DEG = 5.0
MATCHERS = ("greedy", "hungarian", "nearest")

_MODULES: dict = {}


def module(target: str):
    if target not in _MODULES:
        _MODULES[target] = course.load(HERE, target)
    return _MODULES[target]


def initial_guess(h, truth, seed: int, rot_deg: float, trans: float) -> np.ndarray:
    """The true pose with an error: rotation +-rot_deg, translation `trans` m in a random direction.

    The error depends on (seed, rot_deg, trans) only, so all variants start from the same guesses.
    """
    rng = np.random.default_rng([seed, int(round(rot_deg * 10)), int(round(trans * 1000))])
    sign = 1.0 if rng.random() < 0.5 else -1.0
    phi = rng.uniform(-math.pi, math.pi)
    return h.compose(truth, [trans * math.cos(phi), trans * math.sin(phi), sign * math.radians(rot_deg)])


# ------------------------------------------------------------------------------------------ workers


def office_cell(job):
    target, variant, rot_deg, trans, seeds = job
    m = module(target)
    h = m.helpers
    world = h.make_world()
    rows = []
    for seed in seeds:
        pair = h.scan_pair(world, seed, **PAIR)
        init = initial_guess(h, pair["truth"], seed, rot_deg, trans)
        t0 = time.perf_counter()
        res = m.scan_match(pair["reference"], pair["current"], init, seed=seed, **VARIANTS[variant])
        seconds = time.perf_counter() - t0
        et, er = h.pose_error(res.pose, pair["truth"])
        rows.append([et, er, res.iterations, seconds, float(res.converged)])
    return variant, rot_deg, trans, rows


def corridor_cell(job):
    target, variant, trans, seeds = job
    m = module(target)
    h = m.helpers
    world = h.make_corridor()
    rows = []
    for seed in seeds:
        pair = h.scan_pair(world, seed, max_step=1.0, max_turn_deg=10.0)
        init = initial_guess(h, pair["truth"], seed, CORRIDOR_ROT_DEG, trans)
        res = m.scan_match(pair["reference"], pair["current"], init, seed=seed, **CORRIDOR[variant])
        et, er = h.pose_error(res.pose, pair["truth"])
        axial = abs(h.compose(h.inverse(pair["truth"]), res.pose)[0])
        rows.append([et, er, axial])
    return variant, trans, rows


def matcher_cell(job):
    target, matcher, deg, seeds = job
    m = module(target)
    h = m.helpers
    match = {"greedy": m.closest_point_matching, "hungarian": h.hungarian_matching, "nearest": h.nearest_matching}[matcher]
    ok = 0
    for seed in seeds:
        s = h.sheet_sets(seed, small_deg=deg)
        res = h.icp_sheet(s["X"], s["P3"], match, m.rigid_transform_svd, 10)
        ok += h.true_partner_rmse(s, "P3", res) < SHEET_SUCCESS_RMSE
    return matcher, deg, int(ok), len(seeds)


def svd_form_cell(job):
    target, form, which, seeds = job
    m = module(target)
    h = m.helpers
    fit = h.svd_fit(form)
    errors, first_reflections = [], 0
    for seed in seeds:
        s = h.sheet_sets(seed)
        first_reflections += np.linalg.det(fit(s["X"], m.closest_point_matching(s["X"], s[which]))[0]) < 0
        errors.append(h.true_partner_rmse(s, which, h.icp_sheet(s["X"], s[which], m.closest_point_matching, fit, 10)))
    errors = np.array(errors)
    return form, which, int(np.sum(errors < SHEET_SUCCESS_RMSE)), len(seeds), float(np.median(errors)), int(first_reflections)


def run_jobs(fn, jobs, workers: int):
    if workers <= 1:
        return [fn(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, jobs, chunksize=max(1, len(jobs) // (4 * workers))))


# ------------------------------------------------------------------------------------------ studies


def sheet_study(m, h, n_seeds: int) -> dict:
    out = {}
    for which in ("P3", "P4"):
        errors = [h.true_partner_rmse(s, which, m.icp(s["X"], s[which])) for s in map(h.sheet_sets, range(n_seeds))]
        out[which] = {"ok": int(np.sum(np.array(errors) < SHEET_SUCCESS_RMSE)), "n": n_seeds,
                      "median_rmse": float(np.median(errors))}
    s = h.sheet_sets(0)
    for which in ("P1", "P2"):
        out[which + "_one_step_rmse_seed0"] = m.icp(s["X"], s[which], do_matching=False, iterations=1).rmse[-1]
        out[which + "_no_matching_rmse_seed0"] = m.icp(s["X"], s[which], do_matching=False).rmse[-1]
    for which in ("P3", "P4"):
        out[which + "_without_matching_rmse_seed0"] = h.true_partner_rmse(s, which, m.icp(s["X"], s[which], do_matching=False))
        out[which + "_rmse_by_iteration_seed0"] = m.icp(s["X"], s[which]).rmse
    return out


def ex3_and_reflection(m, h, n_seeds: int) -> dict:
    rng = np.random.default_rng(2023)
    worst = {2: 0.0, 3: 0.0}
    for d in (2, 3):
        for _ in range(500):
            X = rng.normal(size=(d, 8))
            for guard in (True, False):
                R, _ = m.rigid_transform_svd(X, X + rng.normal(size=(d, 1)), guard=guard)
                worst[d] = max(worst[d], float(np.abs(R - np.eye(d)).max()))
    reflections, guarded_bad, worst_deg = 0, 0, 0.0
    for seed in range(n_seeds):
        r = np.random.default_rng(seed)
        line = np.stack([np.linspace(-3, 3, 12), np.zeros(12)])
        P = line + 0.02 * r.normal(size=line.shape)
        angle = r.uniform(-np.pi, np.pi)
        X = h.rot2(angle) @ (line + 0.02 * r.normal(size=line.shape))
        R_plain, _ = m.rigid_transform_svd(X, P, guard=False)
        R_guard, _ = m.rigid_transform_svd(X, P, guard=True)
        reflections += np.linalg.det(R_plain) < 0
        guarded_bad += np.linalg.det(R_guard) < 0
        worst_deg = max(worst_deg, abs(math.degrees(float(h.wrap(math.atan2(R_guard[1, 0], R_guard[0, 0]) - angle)))))
    P = np.random.default_rng(9).normal(size=(2, 10))
    X = np.diag([1.0, -1.0]) @ P
    return {"identity_max_abs_error": {"2d": worst[2], "3d": worst[3], "sets_per_dimension": 500},
            "nearly_collinear": {"n": n_seeds, "unguarded_reflections": int(reflections),
                                 "guarded_reflections": int(guarded_bad), "guarded_max_rotation_error_deg": worst_deg},
            "mirrored_set_det": {"unguarded": float(np.linalg.det(m.rigid_transform_svd(X, P, guard=False)[0])),
                                 "guarded": float(np.linalg.det(m.rigid_transform_svd(X, P, guard=True)[0]))}}


def summarize_office(results, rotations, translations) -> dict:
    out = {}
    for variant in VARIANTS:
        cells = {(r, t): np.array(rows) for v, r, t, rows in results if v == variant}
        allrows = np.concatenate(list(cells.values()))
        success = lambda a: (a[:, 0] <= SUCCESS_M) & (a[:, 1] <= SUCCESS_DEG)  # noqa: E731
        ok_all = success(allrows)
        by_rot = [[int(success(np.concatenate([cells[(r, t)] for t in translations])).sum()),
                   int(sum(len(cells[(r, t)]) for t in translations))] for r in rotations]
        by_trans = [[int(success(np.concatenate([cells[(r, t)] for r in rotations])).sum()),
                     int(sum(len(cells[(r, t)]) for r in rotations))] for t in translations]
        grid = [[int(success(cells[(r, t)]).sum()) for t in translations] for r in rotations]
        out[variant] = {
            "success_by_rotation": by_rot, "success_by_translation": by_trans, "success_grid": grid,
            "success_total": [int(ok_all.sum()), len(allrows)],
            "success_at_zero_error": [int(success(cells[(rotations[0], translations[0])]).sum()),
                                      len(cells[(rotations[0], translations[0])])],
            "median_iterations": float(np.median(allrows[:, 2])),
            "mean_iterations": float(np.mean(allrows[:, 2])),
            "median_time_ms": float(1000 * np.median(allrows[:, 3])),
            "median_time_per_iteration_ms": float(1000 * np.median(allrows[:, 3] / np.maximum(allrows[:, 2], 1))),
            "converged_fraction": float(np.mean(allrows[:, 4])),
            "median_error_m_of_successes": float(np.median(allrows[ok_all, 0])) if ok_all.any() else None,
            "median_error_deg_of_successes": float(np.median(allrows[ok_all, 1])) if ok_all.any() else None,
        }
    return out


def summarize_corridor(results, translations) -> dict:
    out = {}
    for variant in CORRIDOR:
        cells = {t: np.array(rows) for v, t, rows in results if v == variant}
        out[variant] = {
            "success_by_translation": [[int(np.sum((cells[t][:, 0] <= SUCCESS_M) & (cells[t][:, 1] <= SUCCESS_DEG))),
                                        len(cells[t])] for t in translations],
            "median_axial_error_m_by_translation": [float(np.median(cells[t][:, 2])) for t in translations],
        }
    return out


# -------------------------------------------------------------------------------------------- plots


def plot_sheet_sets(m, h, path) -> None:
    s = h.sheet_sets(0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, which, title in ((axes[0], "P3", "P3: 10 deg, shuffled"), (axes[1], "P4", "P4: 110 deg, shuffled")):
        res = m.icp(s["X"], s[which])
        ax.scatter(*s["X"], s=40, color="0.15", label="X (reference)", zorder=3)
        ax.scatter(*s[which], s=40, color=h.SERIES[1], label="P at the start", zorder=3)
        ax.scatter(*res.pairs, s=40, color=h.SERIES[0], label="P after 10 iterations", zorder=4)
        for j in range(s["X"].shape[1]):
            ax.plot([s["X"][0, j], res.pairs[0, j]], [s["X"][1, j], res.pairs[1, j]], color="0.6", lw=0.8)
        ax.set_title(title)
        ax.set_aspect("equal")
        h.style_axes(ax)
        ax.legend(fontsize=8, loc="lower left")
    ax = axes[2]
    for i, which in enumerate(("P3", "P4")):
        ax.semilogy(m.icp(s["X"], s[which]).rmse, marker="o", ms=5, lw=1.8, color=h.SERIES[i], label=which)
    ax.set_xlabel("iteration")
    ax.set_ylabel("RMSE of the pairs")
    ax.set_title("Greedy matching + SVD, seed 0")
    h.style_axes(ax)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_matchers(h, matchers: dict, angles, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, name in enumerate(MATCHERS):
        ok = np.array([c[0] for c in matchers[name]])
        n = np.array([c[1] for c in matchers[name]])
        lo, hi = zip(*(h.wilson_interval(int(a), int(b)) for a, b in zip(ok, n)))
        ax.fill_between(angles, lo, hi, color=h.SERIES[i], alpha=0.15, lw=0)
        ax.plot(angles, ok / n, marker="o", ms=5, lw=1.8, color=h.SERIES[i], label=name)
    ax.set_xlabel("rotation of the shuffled set (deg)")
    ax.set_ylabel("success rate (RMSE < 0.2)")
    ax.set_title("Sheet ICP on the shuffled L: matching method (95 % intervals)")
    ax.set_ylim(-0.03, 1.03)
    h.style_axes(ax)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_basin(h, office: dict, rotations, translations, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    styles = {"p2p": "--", "p2l": "-"}
    colors = {"none": h.SERIES[0], "distance": h.SERIES[1], "trimmed": h.SERIES[2]}
    for ax, key, xs, xlabel in ((axes[0], "success_by_rotation", rotations, "initial rotation error (deg)"),
                                (axes[1], "success_by_translation", translations, "initial translation error (m)")):
        for variant in ("p2p", "p2p_distance", "p2p_trimmed", "p2l", "p2l_distance", "p2l_trimmed"):
            metric, _, rejection = variant.partition("_")
            rate = [a / b for a, b in office[variant][key]]
            ax.plot(xs, rate, ls=styles[metric], marker="o", ms=5, lw=1.8, color=colors[rejection or "none"],
                    label=f"{'point-to-point' if metric == 'p2p' else 'point-to-line'}, {rejection or 'no'} rejection")
        ax.set_xlabel(xlabel)
        h.style_axes(ax)
    axes[0].set_ylabel(f"success rate (< {SUCCESS_M} m and < {SUCCESS_DEG:g} deg)")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].set_title("Averaged over the translation errors")
    axes[1].set_title("Averaged over the rotation errors")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("2D ICP variants on simulated LiDAR scan pairs with partial overlap")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_sampling(h, office: dict, corridor: dict, rotations, corridor_translations, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    labels = {"p2l_trimmed": "all points", "p2l_trimmed_uniform60": "uniform, 60 points",
              "p2l_trimmed_normal60": "normal-space, 60 points"}
    for i, (variant, label) in enumerate(labels.items()):
        axes[0].plot(rotations, [a / b for a, b in office[variant]["success_by_rotation"]], marker="o", ms=5, lw=1.8,
                     color=h.SERIES[i], label=label)
    axes[0].set_title("Office: point-to-line, trimmed")
    axes[0].set_xlabel("initial rotation error (deg)")
    labels = {"all": "all points", "uniform30": "uniform, 30 points", "normal_space30": "normal-space, 30 points"}
    for i, (variant, label) in enumerate(labels.items()):
        axes[1].plot(corridor_translations, [a / b for a, b in corridor[variant]["success_by_translation"]], marker="o",
                     ms=5, lw=1.8, color=h.SERIES[i], label=label)
    axes[1].set_title(f"Corridor with niches: rotation error {CORRIDOR_ROT_DEG:g} deg")
    axes[1].set_xlabel("initial translation error (m)")
    axes[0].set_ylabel("success rate")
    axes[0].set_ylim(-0.03, 1.03)
    for ax in axes:
        h.style_axes(ax)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_example(m, h, path) -> None:
    world = h.make_world()
    pair = h.scan_pair(world, 3, **PAIR)
    init = initial_guess(h, pair["truth"], 3, 30.0, 0.5)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    panels = (("start: 30 deg, 0.5 m error", init),
              ("point-to-point, no rejection", m.scan_match(pair["reference"], pair["current"], init, **VARIANTS["p2p"]).pose),
              ("point-to-line, trimmed", m.scan_match(pair["reference"], pair["current"], init).pose))
    for ax, (title, pose) in zip(axes, panels):
        ref_world = h.apply_pose(pair["pose_a"], pair["reference"])
        cur_world = h.apply_pose(h.compose(pair["pose_a"], pose), pair["current"])
        h.plot_world(ax, world)
        ax.scatter(*ref_world.T, s=4, color="0.35", label="reference scan")
        ax.scatter(*cur_world.T, s=4, color=h.SERIES[1], label="current scan")
        et, er = h.pose_error(pose, pair["truth"])
        ax.set_title(f"{title}\nerror {et:.3f} m, {er:.2f} deg", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(fontsize=8, loc="upper right", markerscale=3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    parser.add_argument("--quick", action="store_true", help="few seeds and a coarse grid")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes")
    args = parser.parse_args()
    target = course.target_name(args.target)
    m = module(target)
    h = m.helpers
    out = course.figures_dir(HERE)
    suffix = "_exercise" if target == "exercise" else ("_quick" if args.quick else "")
    t_start = time.perf_counter()
    if args.quick:
        n_sheet, n_match, n_forms, n_refl, n_office, n_corr = 50, 20, 50, 100, 3, 8
        rotations, translations, angles = [0, 30, 60, 90], [0.0, 0.5, 1.0], list(range(0, 181, 30))
    else:
        n_sheet, n_match, n_forms, n_refl, n_office, n_corr = 300, 100, 300, 200, 30, 60
        rotations, translations, angles = list(range(0, 91, 10)), [0.0, 0.25, 0.5, 0.75, 1.0], list(range(0, 181, 10))
    corridor_translations = [0.0, 0.25, 0.5, 0.75, 1.0]

    results = {"target": target, "quick": args.quick, "workers": args.workers,
               "success_rule": {"scan_match": f"translation error <= {SUCCESS_M} m and rotation error <= {SUCCESS_DEG} deg",
                                "sheet_sets": f"RMSE to the true partners < {SHEET_SUCCESS_RMSE}"}}
    results["sheet"] = sheet_study(m, h, n_sheet)
    matcher_rows = run_jobs(matcher_cell, [(target, name, deg, list(range(n_match))) for name in MATCHERS for deg in angles],
                            args.workers)
    results["matchers"] = {"angles_deg": angles, "n": n_match,
                           **{name: [[ok, n] for nm, _, ok, n in matcher_rows if nm == name] for name in MATCHERS}}
    form_rows = run_jobs(svd_form_cell, [(target, form, which, list(range(n_forms))) for form in h.SVD_FORMS
                                         for which in ("P3", "P4")], args.workers)
    results["svd_forms"] = {form: {which: {"ok": ok, "n": n, "median_rmse": med, "first_step_reflections": first}
                                   for f, which, ok, n, med, first in form_rows if f == form} for form in h.SVD_FORMS}
    s0 = [h.sheet_sets(seed) for seed in range(n_forms)]
    results["svd_forms"]["true_pairs_first_step_reflections"] = int(sum(
        np.linalg.det(h.svd_fit("deck_as_printed")(s["X"], s["P1"])[0]) < 0 for s in s0))
    known = {"sets": 0, "framework_form_equals_ours": 0, "third_output_is_a_reflection": 0}
    for s in s0:
        for name in ("P1", "P2"):                     # known pairs: does the framework's product still work?
            X, P = s["X"], s[name]
            known["sets"] += 1
            known["framework_form_equals_ours"] += bool(np.allclose(
                h.svd_fit("third_output_transposed")(X, P)[0], h.svd_fit("deck_with_guard")(X, P)[0], atol=1e-9))
            W = (X - X.mean(axis=1, keepdims=True)) @ (P - P.mean(axis=1, keepdims=True)).T
            known["third_output_is_a_reflection"] += bool(np.linalg.det(np.linalg.svd(W)[2]) < 0)
    results["svd_forms"]["known_pairs"] = known
    results["ex3_and_reflection"] = ex3_and_reflection(m, h, n_refl)

    world = h.make_world()
    overlaps = [h.overlap_fraction(**{k: v for k, v in h.scan_pair(world, s, **PAIR).items()
                                      if k in ("reference", "current", "truth")}) for s in range(n_office)]
    seeds = list(range(n_office))
    office_rows = run_jobs(office_cell, [(target, v, r, t, seeds) for v in VARIANTS for r in rotations for t in translations],
                           args.workers)
    results["office"] = {"rotations_deg": rotations, "translations_m": translations, "seeds_per_cell": n_office,
                         "scan_pair": PAIR, "lidar": {"beams": 271, "fov_deg": 270, "max_range_m": 10.0, "noise_m": 0.01},
                         "overlap_fraction": {"min": float(np.min(overlaps)), "median": float(np.median(overlaps)),
                                              "max": float(np.max(overlaps))},
                         "variants": summarize_office(office_rows, rotations, translations)}
    corridor_rows = run_jobs(corridor_cell, [(target, v, t, list(range(n_corr))) for v in CORRIDOR
                                             for t in corridor_translations], args.workers)
    results["corridor"] = {"translations_m": corridor_translations, "rotation_deg": CORRIDOR_ROT_DEG, "seeds_per_cell": n_corr,
                           "variants": summarize_corridor(corridor_rows, corridor_translations)}
    results["runtime_s"] = time.perf_counter() - t_start

    plot_sheet_sets(m, h, out / f"sheet10_sheet_sets{suffix}.png")
    plot_matchers(h, results["matchers"], angles, out / f"sheet10_matchers{suffix}.png")
    plot_basin(h, results["office"]["variants"], rotations, translations, out / f"sheet10_basin{suffix}.png")
    plot_sampling(h, results["office"]["variants"], results["corridor"]["variants"], rotations, corridor_translations,
                  out / f"sheet10_sampling{suffix}.png")
    plot_example(m, h, out / f"sheet10_example_match{suffix}.png")
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")

    sheet = results["sheet"]
    print(f"sheet sets: P3 {sheet['P3']['ok']}/{sheet['P3']['n']}, P4 {sheet['P4']['ok']}/{sheet['P4']['n']} aligned")
    for form in h.SVD_FORMS:
        row = results["svd_forms"][form]
        print(f"  {form:38s} P3 {row['P3']['ok']:3d}/{row['P3']['n']}  P4 {row['P4']['ok']:3d}/{row['P4']['n']}  "
              f"first step a reflection: {row['P3']['first_step_reflections']}, {row['P4']['first_step_reflections']}")
    refl = results["ex3_and_reflection"]["nearly_collinear"]
    print(f"reflections without the guard: {refl['unguarded_reflections']}/{refl['n']}, with: {refl['guarded_reflections']}")
    for name, row in results["office"]["variants"].items():
        ok, n = row["success_total"]
        print(f"  {name:24s} success {ok:5d}/{n}  zero error {row['success_at_zero_error']}  "
              f"iterations {row['mean_iterations']:.1f}  {row['median_time_ms']:.1f} ms")
    print(f"runtime {results['runtime_s']:.0f} s. Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
