"""Figures of the experiments (static PNG). One color per filter in every figure:
EKF-SLAM blue, FastSLAM N=100 orange, N=10 aqua, N=1000 yellow; policies magenta and violet.
Palette: the reference categorical palette of the dataviz skill (slots 1-5, 7).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 110, "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0, "legend.frameon": False,
    "axes.titlesize": 10, "axes.titleweight": "bold",
})


def _g(s, exp, **variant):
    """The result group of `exp` whose variant equals `variant` exactly."""
    for g in s.get(exp, {}).values():
        if isinstance(g, dict) and g.get("variant") == variant:
            return g
    return None


def _m(g, k):
    v = g.get(k) if g else None
    return np.nan if not v or v.get("mean") is None else v["mean"]


def _sd(g, k):
    v = g.get(k) if g else None
    return np.nan if not v or v.get("std") is None else v["std"]


def _med(g, k):
    v = g.get(k) if g else None
    return np.nan if not v or v.get("median") is None else v["median"]


def make_figures(s: dict, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    made = []
    for fn in (fig_nees_over_time, fig_particle_sweep, fig_noise_sweep, fig_degeneracy, fig_unknown_da, fig_scaling,
               fig_course_alpha):
        try:
            p = fn(s, out_dir)
            if p:
                made.append(p)
        except (KeyError, TypeError, ValueError, IndexError) as e:  # a partial JSON skips the figure
            print(f"[plots] {fn.__name__} skipped: {e}")
    print(f"[plots] wrote {len(made)} figures to {out_dir}")
    return made


def fig_nees_over_time(s, out_dir):
    if "main" not in s:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    series = [("EKF-SLAM", _g(s, "main", kind="ekf"), BLUE), ("FastSLAM N=10", _g(s, "particles", kind="fs", n=10), AQUA),
              ("FastSLAM N=100", _g(s, "main", kind="fs", n=100), ORANGE),
              ("FastSLAM N=1000", _g(s, "particles", kind="fs", n=1000), YELLOW)]
    for label, g, c in series:
        if g:
            y = np.array(g["pose_nees_curve_mean"], dtype=float)
            ax.plot(np.arange(1, len(y) + 1), y, color=c, label=f"{label} ({g['runs']} runs)")
    g = _g(s, "main", kind="ekf")
    lo, hi = g["pose_nees_band_95"]
    ax.axhspan(lo, hi, color=GRID, zorder=0, label="95 % band of the mean for an exact filter")
    ax.axhline(3, color=TEXT2, lw=1, ls="--", label="exact filter: 3")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("mean pose NEES (3 DoF)")
    ax.set_title("Pose consistency over time, course-like world, 9 landmarks")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    return _save(fig, out_dir / "01_nees_over_time.png")


def fig_particle_sweep(s, out_dir):
    if "particles" not in s:
        return None
    gs = sorted([g for g in s["particles"].values()], key=lambda g: g["variant"]["n"])
    N = np.array([g["variant"]["n"] for g in gs])
    ekf = _g(s, "main", kind="ekf")
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.0))
    for ax, key, title, fn in ((axes[0], "ate", "trajectory ATE [m]", _m), (axes[1], "lm_rmse", "landmark RMSE [m]", _m),
                               (axes[2], "pose_nees_mean", "median of time-mean pose NEES", _med),
                               (axes[3], "ms_per_step", "time per step [ms]", _m)):
        y = np.array([fn(g, key) for g in gs])
        ax.plot(N, y, "o-", color=ORANGE, ms=4, label="FastSLAM")
        if key in ("ate", "lm_rmse"):
            se = np.array([_sd(g, key) / np.sqrt(g["runs"]) for g in gs])
            ax.fill_between(N, y - 1.96 * se, y + 1.96 * se, color=ORANGE, alpha=0.2, lw=0)
        if ekf and key in ekf:
            ax.axhline(fn(ekf, key), color=BLUE, ls="--", lw=1.5, label="EKF-SLAM")
        if key == "pose_nees_mean":
            ax.axhline(3, color=TEXT2, lw=1, ls=":")
            ax.set_yscale("log")
        if key == "ms_per_step":
            ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xlabel("particles N")
        ax.set_title(title, fontsize=9)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"FastSLAM 1.0 against the number of particles ({gs[0]['runs']} runs each)", fontsize=10, fontweight="bold")
    return _save(fig, out_dir / "02_particle_sweep.png")


def fig_noise_sweep(s, out_dir):
    if "noise" not in s:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0))
    for kind, n, c, label in (("ekf", None, BLUE, "EKF-SLAM"), ("fs", 100, ORANGE, "FastSLAM N=100")):
        gs = sorted([g for g in s["noise"].values() if g["variant"]["kind"] == kind], key=lambda g: g["variant"]["alpha_scale"])
        a = [g["variant"]["alpha_scale"] for g in gs]
        axes[0].plot(a, [_m(g, "pose_nees_mean") for g in gs], "o-", color=c, ms=4, label=label)
        axes[1].plot(a, [_m(g, "ate") for g in gs], "o-", color=c, ms=4, label=label)
    axes[0].axhline(3, color=TEXT2, lw=1, ls=":")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("motion noise: alpha / alpha of sheet 09")
    axes[0].set_title("mean pose NEES (3 = consistent)", fontsize=9)
    axes[1].set_title("trajectory ATE [m]", fontsize=9)
    axes[0].legend(fontsize=8)
    return _save(fig, out_dir / "03_noise_sweep.png")


def fig_degeneracy(s, out_dir):
    if "degeneracy" not in s:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
    styles = [(10, "always", "sus", AQUA, "N=10, SUS every step"), (100, "always", "sus", ORANGE, "N=100, SUS every step"),
              (1000, "always", "sus", YELLOW, "N=1000, SUS every step"),
              (100, "always", "multinomial", MAGENTA, "N=100, multinomial every step"),
              (100, "neff", "sus", VIOLET, "N=100, SUS if n_eff < N/2")]
    for n, pol, rs, c, label in styles:
        g = next((g for g in s["degeneracy"].values() if g["variant"].get("n") == n and g["variant"].get("policy") == pol
                  and g["variant"].get("resampler") == rs), None)
        if not g:
            continue
        p = np.array(g["ancestor_profile_mean_101"], dtype=float)
        axes[0].plot(np.linspace(0, 100, len(p)), p, color=c, label=label)
        r = np.array(g["distinct_roots_curve_mean"], dtype=float)
        axes[1].plot(np.arange(len(r)), r, color=c, label=label)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("time along the run [% of steps]")
    axes[0].set_ylabel("distinct ancestors (mean of runs)")
    axes[0].set_title("Ancestors of the final particles", fontsize=9)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("distinct start particles alive")
    axes[1].set_title("Start particles that still have descendants", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.suptitle("Path degeneracy: two laps, 20 landmarks, 100 runs each", fontsize=10, fontweight="bold")
    return _save(fig, out_dir / "04_degeneracy.png")


def fig_unknown_da(s, out_dir):
    if "unknown_da" not in s:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    for kind, c, label in (("ekf_nn", BLUE, "EKF-SLAM, nearest neighbour"), ("fs_ml", ORANGE, "FastSLAM N=100, ML per particle")):
        for a, ls in ((1.0, "-"), (3.0, "--")):
            gs = sorted([g for g in s["unknown_da"].values() if g["variant"]["kind"] == kind and g["variant"]["alpha_scale"] == a],
                        key=lambda g: g["variant"]["M"])
            M = [g["variant"]["M"] for g in gs]
            axes[0].plot(M, [100 * _m(g, "wrong_rate") for g in gs], "o" + ls, color=c, ms=4, label=f"{label}, alpha x{a:g}")
            axes[1].plot(M, [_m(g, "ate") for g in gs], "o" + ls, color=c, ms=4)
            axes[2].plot(M, [_m(g, "duplicates") for g in gs], "o" + ls, color=c, ms=4)
    axes[0].set_title("wrong associations [%]", fontsize=9)
    axes[1].set_title("trajectory ATE [m]", fontsize=9)
    axes[2].set_title("duplicate landmarks in the map", fontsize=9)
    for ax in axes:
        ax.set_xlabel("landmarks in the 10 m x 10 m world")
    axes[0].legend(fontsize=7)
    return _save(fig, out_dir / "05_unknown_da.png")


def fig_scaling(s, out_dir):
    if "scaling" not in s:
        return None
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    colors = {"ekf": BLUE, "fs N=10": AQUA, "fs N=100": ORANGE, "fs N=100 neff": VIOLET}
    names = {"ekf": "EKF-SLAM", "fs N=10": "FastSLAM N=10", "fs N=100": "FastSLAM N=100",
             "fs N=100 neff": "FastSLAM N=100, n_eff resampling"}
    for label, b in s["scaling"]["bins"].items():
        sl = b["loglog_slope_upper80pct"]
        ax.plot(b["n_map"], b["median_ms"], "o-", ms=3, color=colors.get(label, TEXT2),
                label=f"{names.get(label, label)} (slope {sl:.2f})" if sl is not None else names.get(label, label))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("landmarks in the map")
    ax.set_ylabel("median time per step [ms]")
    ax.set_title(f"Cost per step, {s['scaling']['M_world']} landmarks, {s['scaling']['readings_per_step']:.1f} readings per step")
    ax.legend(fontsize=8)
    return _save(fig, out_dir / "06_scaling.png")


def fig_course_alpha(s, out_dir):
    study = s.get("course", {}).get("ekf_study")
    if not study:
        return None
    grid = study["alpha_grid"]
    a = [r["alpha_scale"] for r in grid]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0))
    axes[0].plot(a, [r["loglik"] for r in grid], "o-", color=BLUE, ms=4)
    axes[0].set_title("innovation log likelihood (higher = better fit)", fontsize=9)
    axes[1].plot(a, [r["lm_rmse"] for r in grid], "o-", color=BLUE, ms=4)
    axes[1].set_title("landmark RMSE against world.dat [m]", fontsize=9)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("motion noise: alpha / alpha of sheet 09")
    fig.suptitle("Course data, EKF-SLAM, R fitted for each alpha", fontsize=10, fontweight="bold")
    return _save(fig, out_dir / "07_course_noise_fit.png")


def _save(fig, path: Path) -> Path:
    from matplotlib.ticker import FuncFormatter, LogLocator

    plain = FuncFormatter(lambda v, _: f"{v:g}")
    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "log":
                lo, hi = (ax.get_xlim() if axis is ax.xaxis else ax.get_ylim())
                decades = np.log10(max(hi, 1e-300) / max(lo, 1e-300))
                axis.set_major_locator(LogLocator(base=10, subs=(1.0,) if decades > 2.5 else (1.0, 2.0, 5.0)))
                axis.set_major_formatter(plain)
                axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
