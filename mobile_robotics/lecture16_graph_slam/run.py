"""Lecture 16: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/lecture16_graph_slam/run.py                     # our solution
  pixi run --frozen -e pora python mobile_robotics/lecture16_graph_slam/run.py --quick --workers 8 # a short run
  pixi run --frozen -e pora python mobile_robotics/lecture16_graph_slam/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pora python mobile_robotics/lecture16_graph_slam/run.py --fetch             # download data sets
The full run takes a few minutes with 32 workers: tools/submit.sh --export=ALL,SHEETS="16" slurms/mobile_robotics.sh
Timings run first, in the main process, one at a time. The seed studies run in --workers processes after them.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import json
import math
import pathlib
import sys
import time
import warnings

import matplotlib.ticker
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402

helpers = course.sibling(HERE / "solution.py", "helpers")
import matplotlib.pyplot as plt  # noqa: E402  (helpers set the Agg backend)

DELTA = math.sqrt(7.814727903251178)            # sqrt of the 95 % quantile of chi-square with 3 dof: 2.80
KERNELS = ("l2", "huber", "cauchy", "gm")
COLORS = {"l2": "tab:red", "huber": "tab:orange", "cauchy": "tab:blue", "gm": "tab:green"}
DATASET_ORDER = ("intel", "mit", "m3500", "m3500_sesync", "csail", "city10000", "ais2klinik")


def finite_or_none(v):
    v = float(v)
    return v if math.isfinite(v) else None


def stats(values):
    """Median and the 10 % and 90 % quantiles of the finite values; the count of non-finite values."""
    a = np.array([np.nan if v is None else v for v in values], dtype=float)
    ok = a[np.isfinite(a)]
    if len(ok) == 0:
        return {"median": None, "q10": None, "q90": None, "n": len(a), "non_finite": len(a)}
    return {"median": float(np.median(ok)), "q10": float(np.quantile(ok, 0.1)), "q90": float(np.quantile(ok, 0.9)),
            "min": float(ok.min()), "max": float(ok.max()), "n": len(a), "non_finite": int(len(a) - len(ok))}


# ---------------------------------------------------------------------------------------------------------------
# Task 1 and Task 2: checks with numbers
# ---------------------------------------------------------------------------------------------------------------

def task1(m) -> dict:
    rng = np.random.default_rng(0)
    xi = rng.uniform([-5, -5, -np.pi], [5, 5, np.pi], (1000, 3))
    xj = rng.uniform([-5, -5, -np.pi], [5, 5, np.pi], (1000, 3))
    z = rng.uniform([-3, -3, -np.pi], [3, 3, np.pi], (1000, 3))
    A, B = m.edge_jacobians(xi, xj, z)
    eps, worst = 1e-6, 0.0
    for k in range(3):
        d = np.zeros(3)
        d[k] = eps
        for which, jac in ((0, A), (1, B)):
            plus = m.edge_error(xi + d, xj, z) if which == 0 else m.edge_error(xi, xj + d, z)
            minus = m.edge_error(xi - d, xj, z) if which == 0 else m.edge_error(xi, xj - d, z)
            diff = np.asarray(plus) - np.asarray(minus)
            diff[:, 2] = helpers.wrap(diff[:, 2])
            worst = max(worst, float(np.abs(np.asarray(jac)[:, :, k] - diff / (2 * eps)).max()))
    su = helpers.slam_utils
    ref = np.array([su.se2_rel_residual(su.se2_between(a, b), c) for a, b, c in zip(xi, xj, z)])
    e = np.asarray(m.edge_error(xi, xj, z))
    dev = np.abs(e - ref)
    dev[:, 2] = np.abs(helpers.wrap(e[:, 2] - ref[:, 2]))
    return {"edges": 1000, "jacobian_fd_max_abs_error": worst, "pora_residual_max_abs_diff": float(dev.max())}


def slide_form_check(m, g, x) -> dict:
    """Course pitfall: deck p26 writes e = z - f(x). Compare its chi2 with ours at the optimum x of graph g.

    f(x) = Xi^-1 Xj. The slide form as a plain vector difference: (tz - f_t, wrap(theta_z - f_theta)).
    With Omega of g2o (given in the frame of the measured pose) the two costs differ; with Omega rotated by
    Rz they agree. A plain difference without wrap breaks on edges whose angle difference crosses pi.
    """
    f = helpers.se2_between(x[g.i], x[g.j])
    plain = g.z - f                                     # no wrap
    wrapped = plain.copy()
    wrapped[:, 2] = helpers.wrap(wrapped[:, 2])
    c, s = np.cos(g.z[:, 2]), np.sin(g.z[:, 2])
    M = np.zeros((g.n_edges, 3, 3))                     # e_ours = -M e_slide, M = blockdiag(Rz^T, 1)
    M[:, 0, 0], M[:, 0, 1], M[:, 1, 0], M[:, 1, 1], M[:, 2, 2] = c, s, -s, c, 1.0
    rotated = np.einsum("mba,mbc,mcd->mad", M, g.info, M)
    ours = float(np.sum(m.edge_chi2(x, g)))
    return {"chi2_ours": ours,
            "chi2_slide_rotated_info": float(np.einsum("ma,mab,mb->", wrapped, rotated, wrapped)),
            "chi2_slide_g2o_info": float(np.einsum("ma,mab,mb->", wrapped, g.info, wrapped)),
            "chi2_slide_no_wrap": float(np.einsum("ma,mab,mb->", plain, rotated, plain)),
            "edges_whose_angle_difference_needs_a_wrap": int(np.sum(np.abs(plain[:, 2]) > np.pi))}


def task2(m) -> dict:
    g = helpers.simulate_manhattan(300, seed=0)
    z = helpers.se2_between(g.truth[g.i], g.truth[g.j])
    start = g.truth.copy()
    start[1:, :2] += np.random.default_rng(1).normal(scale=0.5, size=(g.n_poses - 1, 2))
    lin = helpers.PoseGraph(start, g.i, g.j, z, g.info, truth=g.truth, kind=g.kind)
    x1 = m.gauss_newton_step(start, lin)
    err = np.abs(x1 - g.truth)
    err[:, 2] = np.abs(helpers.wrap(x1[:, 2] - g.truth[:, 2]))          # -pi and +pi are the same heading
    small = helpers.simulate_manhattan(100, seed=0)
    H, _ = m.build_system(small.poses, small)
    ev = np.linalg.eigvalsh(H.toarray())
    before = float(np.sum(m.edge_chi2(g.poses, g)))
    after = float(np.sum(m.edge_chi2(m.gauss_newton_step(g.poses, g), g)))
    return {"linear_case": {"poses": g.n_poses, "max_abs_error_after_one_step": float(err.max()),
                            "chi2_after_one_step": float(np.sum(m.edge_chi2(x1, lin)))},
            "gauge": {"poses": small.n_poses, "smallest_eigenvalues_over_largest": (ev[:5] / ev[-1]).tolist()},
            "one_step_simulated": {"poses": g.n_poses, "edges": g.n_edges, "chi2_before": before, "chi2_after": after}}


# ---------------------------------------------------------------------------------------------------------------
# Task 3: the loop on the public data sets and on simulated graphs
# ---------------------------------------------------------------------------------------------------------------

def gradient_norm(m, g, x) -> float:
    _, b = m.build_system(x, g)
    return float(np.abs(b.reshape(-1, 3)[1:]).max())


def run_dataset(m, name) -> tuple:
    """GN and LM (100 linear solves at most) from the initial guess of the file. Returns (numbers, graph, end poses)."""
    g = helpers.load_dataset(name)
    out = {"poses": g.n_poses, "edges": g.n_edges, "loops": int(np.sum(g.kind == helpers.LOOP)),
           "source": helpers.DATASETS[name].source}
    finals = {}
    for method in ("gn", "lm"):
        x, log = m.optimize(g, method=method, max_iters=100)
        finals[method] = x
        out[method] = {"chi2_start": log["chi2"][0], "chi2_end": finite_or_none(log["chi2"][-1]),
                       "chi2_max": finite_or_none(max(log["chi2"])), "iterations": log["iterations"],
                       "accepted": len(log["chi2"]) - 1, "seconds": log["seconds"],
                       "converged": log["converged"], "stop": log["stop"],
                       "max_abs_gradient_end": finite_or_none(gradient_norm(m, g, x)) if np.all(np.isfinite(x)) else None,
                       "chi2_curve": [finite_or_none(c) for c in log["chi2"]]}
    dof = 3 * g.n_edges - 3 * (g.n_poses - 1)
    out["dof"] = dof
    out["gn"]["chi2_over_dof"] = finite_or_none(out["gn"]["chi2_end"] / dof) if out["gn"]["chi2_end"] else None
    return out, g, finals


def intel_lm_long(m, g) -> dict:
    """LM with 1000 linear solves on Intel: how many solves does it need to reach the GN minimum?"""
    x, log = m.optimize(g, method="lm", max_iters=1000)
    gn_min = 215.8302
    reach = next((k for k, c in enumerate(log["chi2"]) if c <= gn_min * 1.001), None)
    return {"chi2_end": log["chi2"][-1], "iterations": log["iterations"], "accepted": len(log["chi2"]) - 1,
            "converged": log["converged"], "seconds": log["seconds"],
            "accepted_steps_to_within_0.1_percent_of_215.83": reach}


def angle_translation_split(m, g, steps=6) -> list:
    """chi2 of the translation part and of the angle part after each GN step (needs a block-diagonal Omega)."""
    rows, x = [], g.poses.copy()
    for k in range(steps + 1):
        e = np.asarray(m.edge_error(x[g.i], x[g.j], g.z))
        rows.append({"step": k,
                     "translation": float(np.einsum("ma,mab,mb->", e[:, :2], g.info[:, :2, :2], e[:, :2])),
                     "angle": float(np.sum(g.info[:, 2, 2] * e[:, 2] ** 2))})
        x = m.gauss_newton_step(x, g)
    return rows


def mit_minima(m, g) -> dict:
    out = {}
    for label, kw in (("gn", {"method": "gn"}), ("lm_damping0_1e-4", {"method": "lm", "damping0": 1e-4}),
                      ("lm_damping0_1", {"method": "lm", "damping0": 1.0})):
        x, log = m.optimize(g, max_iters=1000, rel_tol=1e-9, **kw)
        out[label] = {"chi2_end": log["chi2"][-1], "iterations": log["iterations"], "converged": log["converged"],
                      "max_abs_gradient_end": gradient_norm(m, g, x)}
    return out


def simulated_seed(args) -> dict:
    target, n, seed = args
    m = course.load(HERE, target)
    g = helpers.simulate_manhattan(n, seed=seed)
    x, log = m.optimize(g, method="gn")
    dof = 3 * g.n_edges - 3 * (g.n_poses - 1)
    return {"seed": seed, "edges": g.n_edges, "loops": int(np.sum(g.kind == helpers.LOOP)),
            "ate_odometry": helpers.ate_rmse(g.poses, g.truth), "ate_gn": helpers.ate_rmse(x, g.truth),
            "chi2_over_dof": log["chi2"][-1] / dof, "iterations": log["iterations"], "seconds": log["seconds"]}


# ---------------------------------------------------------------------------------------------------------------
# Task 4: false loop closures
# ---------------------------------------------------------------------------------------------------------------

def quiet():
    """Diverging runs (recorded as None) warn about singular matrices and overflow. The study keeps them silent."""
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")


def robust_sim_seed(args) -> list:
    target, n, seed, fractions = args
    quiet()
    m = course.load(HERE, target)
    clean = helpers.simulate_manhattan(n, seed=seed)
    n_loops = int(np.sum(clean.kind == helpers.LOOP))
    rows = []
    for frac in fractions:
        g = helpers.add_false_loops(clean, int(round(frac * n_loops)), seed=1000 + seed)
        for kernel in KERNELS:
            x, log = m.optimize(g, kernel=kernel, delta=DELTA, max_iters=100)
            row = {"seed": seed, "fraction": frac, "false": int(np.sum(g.kind == helpers.FALSE_LOOP)),
                   "kernel": kernel, "ate": finite_or_none(helpers.ate_rmse(x, g.truth)) if np.all(np.isfinite(x)) else None,
                   "iterations": log["iterations"], "converged": log["converged"]}
            if kernel != "l2" and np.all(np.isfinite(x)):
                w = m.robust_weight(m.edge_chi2(x, g), kernel, DELTA)
                if row["false"]:
                    row["false_weight_below_0.1"] = float(np.mean(w[g.kind == helpers.FALSE_LOOP] < 0.1))
                row["true_loop_weight_above_0.5"] = float(np.mean(w[g.kind == helpers.LOOP] > 0.5))
            rows.append(row)
    return rows


def robust_intel_case(args) -> list:
    target, frac, seed = args
    quiet()
    m = course.load(HERE, target)
    g = helpers.load_dataset("intel")
    ref, _ = m.optimize(g)
    n_loops = int(np.sum(g.kind == helpers.LOOP))
    gf = helpers.add_false_loops(g, int(round(frac * n_loops)), seed=seed)
    rows = []
    for kernel in KERNELS:
        for start_name, start in (("odometry", gf.poses), ("clean_optimum", ref)):
            if start_name == "clean_optimum" and kernel in ("l2", "huber"):
                continue
            x, log = m.optimize(gf, start, kernel=kernel, delta=DELTA, max_iters=100)
            dev = helpers.ate_rmse(x, ref) if np.all(np.isfinite(x)) else float("nan")
            rows.append({"fraction": frac, "seed": seed, "false": int(np.sum(gf.kind == helpers.FALSE_LOOP)),
                         "kernel": kernel, "start": start_name, "deviation": finite_or_none(dev),
                         "iterations": log["iterations"], "stop": log["stop"]})
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Task 5: sparsity
# ---------------------------------------------------------------------------------------------------------------

def best_time(fn, repeat=3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def scaling(m, sizes, dense_max, natural_max) -> list:
    rows = []
    for n in sizes:
        g = helpers.simulate_manhattan(n, seed=0, grid=max(12, int(round(math.sqrt(n / 3.5)))))
        H, b = m.build_system(g.poses, g)
        row = {"poses": n, "edges": g.n_edges, "nnz_H": int(H.nnz), "fill_H": H.nnz / float(H.shape[0]) ** 2,
               "seconds_build": best_time(lambda: m.build_system(g.poses, g)),
               "seconds_sparse": best_time(lambda: m.solve_step(H, b)),
               "factor_nnz_colamd": m.factor_nnz(H, ordering="COLAMD"),
               "factor_nnz_mmd": m.factor_nnz(H, ordering="MMD_AT_PLUS_A")}
        if n <= dense_max:
            row["seconds_dense"] = best_time(lambda: m.solve_dense(H, b), repeat=2 if n > 1000 else 3)
            row["dense_matches_sparse"] = float(np.abs(m.solve_dense(H, b) - m.solve_step(H, b)).max())
        if n <= natural_max:
            row["factor_nnz_natural"] = m.factor_nnz(H, ordering="NATURAL")
        rows.append(row)
        print(f"  scaling n={n}: sparse {row['seconds_sparse']:.4f} s"
              + (f", dense {row['seconds_dense']:.3f} s" if "seconds_dense" in row else ""), flush=True)
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------

def fig_simulated(m, out, suffix):
    g = helpers.simulate_manhattan(500, seed=0)
    x, _ = m.optimize(g)
    n_loops = int(np.sum(g.kind == helpers.LOOP))
    gf = helpers.add_false_loops(g, int(round(0.1 * n_loops)), seed=1000)
    x_l2, _ = m.optimize(gf)
    x_c, _ = m.optimize(gf, kernel="cauchy", delta=DELTA)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))

    def aligned(p):
        r, t = helpers.align_rigid(p, g.truth)
        q = p.copy()
        q[:, :2] = p[:, :2] @ r.T + t
        return q

    ax = axes[0]
    helpers.plot_graph(ax, g, g.truth, color="0.2", label="truth", loops=False, lw=1.2)
    helpers.plot_graph(ax, g, aligned(g.poses), color="tab:red", label="odometry guess", loops=False)
    ax.set_title(f"odometry guess: ATE {helpers.ate_rmse(g.poses, g.truth):.2f} m", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    ax = axes[1]
    helpers.plot_graph(ax, g, aligned(x), label="Gauss-Newton", color="tab:blue")
    ax.set_title(f"GN with {n_loops} loop closures: ATE {helpers.ate_rmse(x, g.truth):.3f} m", fontsize=9)
    ax = axes[2]
    helpers.plot_graph(ax, gf, aligned(x_l2), color="tab:red", label=f"L2: ATE {helpers.ate_rmse(x_l2, g.truth):.2f} m",
                       loops=False)
    helpers.plot_graph(ax, gf, aligned(x_c), color="tab:blue", label=f"Cauchy: ATE {helpers.ate_rmse(x_c, g.truth):.3f} m")
    ax.set_title(f"{int(np.sum(gf.kind == helpers.FALSE_LOOP))} false loop closures (red)", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Simulated Manhattan graph, 500 poses, seed 0", fontsize=10)
    helpers.savefig(fig, out / f"l16_simulated{suffix}.png")


def fig_datasets(graphs, finals, out, suffix):
    names = [n for n in DATASET_ORDER if n in graphs and n != "m3500_sesync"]
    fig, axes = plt.subplots(2, len(names), figsize=(2.9 * len(names), 5.8), squeeze=False)
    for k, name in enumerate(names):
        g = graphs[name]
        helpers.plot_graph(axes[0, k], g, g.poses, title=f"{name}: odometry guess", color="tab:red", loops=False, lw=0.5)
        helpers.plot_graph(axes[1, k], g, finals[name]["gn"], title=f"{name}: after GN", color="tab:blue", loops=False,
                           lw=0.5)
    helpers.savefig(fig, out / f"l16_datasets{suffix}.png")


def fig_chi2(res3, out, suffix):
    ds = res3["datasets"]
    names = [n for n in DATASET_ORDER if n in ds]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    for k, name in enumerate(names):
        col = plt.cm.tab10(k)
        for method, ls in (("gn", "-"), ("lm", ":")):
            curve = [c for c in ds[name][method]["chi2_curve"] if c is not None]
            ax.semilogy(np.arange(len(curve)) + 1, curve, ls, color=col, lw=1.2, label=f"{name} {method.upper()}")
    ax.set_xscale("log")
    ax.set_xlabel("1 + accepted steps")
    ax.set_ylabel("chi2")
    ax.set_title("chi2 after each accepted step (GN: solid, LM: dotted)", fontsize=9)
    ax.legend(fontsize=6, ncol=2)
    ax = axes[1]
    if "intel_split" in res3:
        rows = res3["intel_split"]
        ax.semilogy([r["step"] for r in rows], [r["translation"] for r in rows], "o-", label="translation part")
        ax.semilogy([r["step"] for r in rows], [r["angle"] for r in rows], "s-", label="angle part")
        ax.set_xlabel("Gauss-Newton step")
        ax.set_ylabel("chi2 part")
        ax.set_title("Intel: step 1 fixes the angles, steps 2-4 the positions", fontsize=9)
        ax.legend(fontsize=8)
    helpers.savefig(fig, out / f"l16_chi2{suffix}.png")


def fig_robust(res4, out, suffix):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    sim = res4["simulated"]["summary"]
    ax = axes[0]
    for kernel in KERNELS:
        fr = sorted({r["fraction"] for r in sim if r["kernel"] == kernel})
        rows = [next(r for r in sim if r["kernel"] == kernel and r["fraction"] == f) for f in fr]
        med = [r["ate"]["median"] for r in rows]
        lo = [r["ate"]["q10"] for r in rows]
        hi = [r["ate"]["q90"] for r in rows]
        ax.plot([100 * f for f in fr], med, "o-", color=COLORS[kernel], label=kernel)
        ax.fill_between([100 * f for f in fr], lo, hi, color=COLORS[kernel], alpha=0.2)
    ax.set_yscale("log")
    ax.set_xlabel("false loop closures (% of true ones)")
    ax.set_ylabel("ATE (m), median and 10-90 %")
    ax.set_title(f"simulated, {res4['simulated']['poses']} poses, {res4['simulated']['seeds']} seeds", fontsize=9)
    ax.legend(fontsize=8)
    ax = axes[1]
    hist = res4["simulated"].get("weights_example")
    if hist:
        bins = np.logspace(-8, 0, 33)
        ax.hist(np.clip(hist["true"], 1e-8, 1), bins=bins, alpha=0.6, label="true loop closures", color="tab:blue")
        ax.hist(np.clip(hist["false"], 1e-8, 1), bins=bins, alpha=0.6, label="false loop closures", color="tab:red")
        ax.set_xscale("log")
        ax.set_xlabel("Cauchy weight at the end")
        ax.set_ylabel("edges")
        ax.set_title(hist["title"], fontsize=9)
        ax.legend(fontsize=8)
    ax = axes[2]
    intel = res4.get("intel", {}).get("summary")
    if intel:
        for kernel in KERNELS:
            for start, ls in (("odometry", "o-"), ("clean_optimum", "s--")):
                rows = [r for r in intel if r["kernel"] == kernel and r["start"] == start]
                if not rows:
                    continue
                fr = [100 * r["fraction"] for r in rows]
                med = [np.nan if r["deviation"]["median"] is None else r["deviation"]["median"] for r in rows]
                ax.plot(fr, med, ls, color=COLORS[kernel], label=f"{kernel}, start {start.replace('_', ' ')}")
        ax.set_yscale("log")
        ax.set_xlabel("false loop closures (% of true ones)")
        ax.set_ylabel("distance to the clean optimum (m), median")
        ax.set_title("Intel with false loop closures", fontsize=9)
        ax.legend(fontsize=6)
    helpers.savefig(fig, out / f"l16_robust{suffix}.png")


def fig_sparsity(m, res5, out, suffix):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    g = helpers.simulate_manhattan(200, seed=0, grid=6, min_gap=10)
    H, _ = m.build_system(g.poses, g)
    Hr = sp.csc_matrix(H)[3:, 3:].tocsc()
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    axes[0].spy(H, markersize=0.3)
    axes[0].set_title(f"H, 200 poses: {H.nnz} of {H.shape[0] ** 2} entries", fontsize=9, pad=16)
    for ax, ordering in ((axes[1], "NATURAL"), (axes[2], "COLAMD")):
        lu = spla.splu(Hr, permc_spec=ordering, diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        ax.spy(lu.L, markersize=0.3)
        ax.set_title(f"factor L, {ordering} order: {lu.L.nnz} entries", fontsize=9, pad=16)
    ax = axes[3]
    rows = res5["scaling"]
    n = [r["poses"] for r in rows]
    fit = res5["time_exponent"]
    ax.loglog(n, [r["seconds_sparse"] for r in rows], "o-", label=f"sparse (spsolve), slope {fit['sparse']:.2f}")
    nd = [r for r in rows if "seconds_dense" in r]
    ax.loglog([r["poses"] for r in nd], [r["seconds_dense"] for r in nd], "s-",
              label=f"dense (np.linalg.solve), slope {fit['dense']:.2f}")
    ax.set_xticks(n)
    ax.set_xticklabels([str(v) for v in n], rotation=45, fontsize=7)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("poses")
    ax.set_ylabel("seconds per linear solve")
    ax.set_title("one solve of H dx = -b", fontsize=9)
    ax.legend(fontsize=7)
    for a in axes[:3]:
        a.tick_params(labelsize=6)
    helpers.savefig(fig, out / f"l16_sparsity{suffix}.png")


def time_exponent(rows, key, n_min=500) -> float:
    """The slope of log(time) against log(poses) from n_min poses on (small graphs are dominated by overhead)."""
    pts = [(r["poses"], r[key]) for r in rows if key in r and r["poses"] >= n_min]
    if len(pts) < 2:
        return float("nan")
    x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    return float(np.polyfit(x, y, 1)[0])


# ---------------------------------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    parser.add_argument("--quick", action="store_true", help="fewer seeds, smaller graphs")
    parser.add_argument("--workers", type=int, default=1, help="processes for the seed studies")
    parser.add_argument("--fetch", action="store_true", help="download the missing data sets, then stop")
    args = parser.parse_args()
    if args.fetch:
        for name in DATASET_ORDER:
            path = helpers.fetch_dataset(name)
            print(f"{name}: {path} ({path.stat().st_size} bytes, sha256 ok)")
        return

    target = course.target_name(args.target)
    m = course.load(HERE, target)
    out = course.figures_dir(HERE, quick=args.quick)
    suffix = "" if target == "solution" else "_exercise"
    seeds = 5 if args.quick else 20
    t_start = time.perf_counter()
    results = {"target": target, "quick": args.quick, "workers": args.workers, "seeds": seeds,
               "date": datetime.date.today().isoformat(), "delta": DELTA, "data_dir": str(helpers.DATA_DIR)}

    print("Task 1, Task 2: checks", flush=True)
    results["task1"] = task1(m)
    results["task2"] = task2(m)

    print("Task 3: public data sets (timed, one at a time)", flush=True)
    res3 = {"datasets": {}, "missing": []}
    graphs, finals = {}, {}
    names = DATASET_ORDER if not args.quick else ("intel", "mit", "m3500", "csail")
    for name in names:
        if not helpers.have_dataset(name):
            res3["missing"].append(name)
            continue
        res3["datasets"][name], graphs[name], finals[name] = run_dataset(m, name)
        d = res3["datasets"][name]
        print(f"  {name}: chi2 {d['gn']['chi2_start']:.4g} -> GN {d['gn']['chi2_end']:.6g} ({d['gn']['iterations']} it, "
              f"{d['gn']['seconds']:.2f} s), LM {d['lm']['chi2_end']:.6g} ({d['lm']['iterations']} solves)", flush=True)
    if "intel" in graphs:
        res3["intel_split"] = angle_translation_split(m, graphs["intel"])
        res3["intel_lm_1000"] = intel_lm_long(m, graphs["intel"])
        results["course_pitfall_slide_form_intel"] = slide_form_check(m, graphs["intel"], finals["intel"]["gn"])
    if "mit" in graphs:
        res3["mit_minima"] = mit_minima(m, graphs["mit"])

    print("Task 5: sparsity (timed, one at a time)", flush=True)
    sizes = (125, 250, 500, 1000, 2000) if args.quick else (125, 250, 500, 1000, 2000, 4000, 8000, 16000)
    res5 = {"scaling": scaling(m, sizes, dense_max=2000, natural_max=2000 if args.quick else 4000), "datasets": {}}
    res5["time_exponent"] = {"sparse": time_exponent(res5["scaling"], "seconds_sparse"),
                             "dense": time_exponent(res5["scaling"], "seconds_dense"), "from_poses": 500}
    for name, g in graphs.items():
        H, _ = m.build_system(finals[name]["gn"], g)
        row = {"poses": g.n_poses, "nnz_H": int(H.nnz), "predicted_nnz": m.hessian_nnz(g.n_poses, g.i, g.j),
               "fill_H": H.nnz / float(H.shape[0]) ** 2, "factor_nnz_colamd": m.factor_nnz(H, ordering="COLAMD")}
        if g.n_poses <= 4000:
            row["factor_nnz_natural"] = m.factor_nnz(H, ordering="NATURAL")
        res5["datasets"][name] = row

    print(f"Task 3, Task 4: seed studies with {args.workers} workers", flush=True)
    n_sim = 300 if args.quick else 1000
    n_rob = 300 if args.quick else 500
    fractions = (0.0, 0.05, 0.1, 0.2, 0.4)
    intel_fracs = (0.05, 0.1, 0.2)
    intel_seeds = 2 if args.quick else 5
    with cf.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        sim_jobs = pool.map(simulated_seed, [(target, n_sim, s) for s in range(seeds)])
        rob_jobs = pool.map(robust_sim_seed, [(target, n_rob, s, fractions) for s in range(seeds)])
        intel_jobs = (pool.map(robust_intel_case, [(target, f, s) for f in intel_fracs for s in range(intel_seeds)])
                      if "intel" in graphs else [])
        sim_rows = list(sim_jobs)
        rob_rows = [r for rows in rob_jobs for r in rows]
        intel_rows = [r for rows in intel_jobs for r in rows]
    res3["simulated"] = {"poses": n_sim, "seeds": seeds, "runs": sim_rows,
                         **{k: stats([r[k] for r in sim_rows]) for k in
                            ("ate_odometry", "ate_gn", "chi2_over_dof", "iterations", "seconds", "edges", "loops")}}
    summary = []
    for frac in fractions:
        for kernel in KERNELS:
            rows = [r for r in rob_rows if r["fraction"] == frac and r["kernel"] == kernel]
            entry = {"fraction": frac, "kernel": kernel, "ate": stats([r["ate"] for r in rows]),
                     "false": stats([r["false"] for r in rows]), "converged": int(sum(r["converged"] for r in rows))}
            for key in ("false_weight_below_0.1", "true_loop_weight_above_0.5"):
                vals = [r[key] for r in rows if key in r]
                if vals:
                    entry[key] = stats(vals)
            summary.append(entry)
    res4 = {"simulated": {"poses": n_rob, "seeds": seeds, "fractions": list(fractions), "summary": summary}}
    clean = helpers.simulate_manhattan(n_rob, seed=0)
    gf = helpers.add_false_loops(clean, int(round(0.2 * np.sum(clean.kind == helpers.LOOP))), seed=1000)
    xc, _ = m.optimize(gf, kernel="cauchy", delta=DELTA)
    w = m.robust_weight(m.edge_chi2(xc, gf), "cauchy", DELTA)
    res4["simulated"]["weights_example"] = {"title": f"seed 0, 20 % false: Cauchy weights at the end",
                                            "true": w[gf.kind == helpers.LOOP].tolist(),
                                            "false": w[gf.kind == helpers.FALSE_LOOP].tolist()}
    if intel_rows:
        isum = []
        for frac in intel_fracs:
            for kernel in KERNELS:
                for start in ("odometry", "clean_optimum"):
                    rows = [r for r in intel_rows if r["fraction"] == frac and r["kernel"] == kernel and r["start"] == start]
                    if rows:
                        isum.append({"fraction": frac, "kernel": kernel, "start": start, "false": rows[0]["false"],
                                     "deviation": stats([r["deviation"] for r in rows]),
                                     "stopped_by_rel_tol": int(sum(r["stop"] == "rel_tol" for r in rows))})
        res4["intel"] = {"seeds": intel_seeds, "fractions": list(intel_fracs), "summary": isum}

    results["task3"], results["task4"], results["task5"] = res3, res4, res5

    print("Figures", flush=True)
    fig_simulated(m, out, suffix)
    if graphs:
        fig_datasets(graphs, finals, out, suffix)
    fig_chi2(res3, out, suffix)
    fig_robust(res4, out, suffix)
    fig_sparsity(m, res5, out, suffix)
    results["seconds_total"] = time.perf_counter() - t_start
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"done in {results['seconds_total']:.0f} s. Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
