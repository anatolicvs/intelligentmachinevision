"""Figures of the lesson from data/results.json and, when it is there, data/upstream_results.json.

    pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.plots
"""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = {"plane_only": "planes only", "hybrid_covariance": "hybrid, covariances (GenZ-LIO)",
          "hybrid_no_disc": "hybrid, no R_disc", "hybrid_uniform": "hybrid, one fixed variance",
          "hybrid_alpha": "hybrid, GenZ-ICP weights"}


def _bars(ax, groups, series, values, errors=None, log=True):
    width = 0.8 / len(series)
    for k, name in enumerate(series):
        x = np.arange(len(groups)) + (k - (len(series) - 1) / 2) * width
        ax.bar(x, values[name], width, yerr=None if errors is None else errors[name], label=name, capsize=1.5)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    if log:
        ax.set_yscale("log")
    ax.grid(alpha=0.3, axis="y")


def corridor(plt, ours, upstream, out):
    worlds = list(ours["worlds"])
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 7.0))
    values = {LABELS[n]: [ours["worlds"][w][n]["ate_rmse"]["mean"] for w in worlds] for n in LABELS}
    errors = {LABELS[n]: [ours["worlds"][w][n]["ate_rmse"]["std"] for w in worlds] for n in LABELS}
    if upstream:
        for key, label in (("plane_only", "upstream program, planes only"), ("hybrid", "upstream program, hybrid")):
            values[label] = [upstream["worlds"][w][key]["ate_rmse"]["mean"] for w in worlds]
            errors[label] = [upstream["worlds"][w][key]["ate_rmse"]["std"] for w in worlds]
    _bars(axes[0], worlds, list(values), values, errors)
    axes[0].set_ylabel("ATE (m), mean and std over the seeds")
    axes[0].set_title(f"Corridor worlds, {ours['distance_m']:.0f} m walk, {ours['seeds']} seeds", fontsize=9)
    axes[0].legend(fontsize=6.5, ncol=2)
    cond = {LABELS[n]: [ours["worlds"][w][n]["cond_t"]["mean"] for w in worlds] for n in ("plane_only", "hybrid_covariance")}
    _bars(axes[1], worlds, list(cond), cond)
    axes[1].set_ylabel("condition number of the\ntranslation block (median of a run)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "01_corridor.png", dpi=120)
    plt.close(fig)


def lambdas(plt, sweep, corridor_result, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for world, runs in sweep["worlds"].items():
        lam = sorted(runs, key=float)
        mean = [runs[k]["ate_rmse"]["mean"] for k in lam]
        std = [runs[k]["ate_rmse"]["std"] for k in lam]
        line = ax.errorbar([float(k) for k in lam], mean, yerr=std, marker="o", capsize=2, label=f"{world}, with R_disc")
        no_disc = corridor_result["worlds"][world]["hybrid_no_disc"]["ate_rmse"]
        ax.errorbar([0.05], [no_disc["mean"]], yerr=[no_disc["std"]], marker="x", ms=9, capsize=2, ls="none",
                    color=line[0].get_color(), label=f"{world}, without R_disc")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("lambda_po, the scale of the point variance")
    ax.set_ylabel("ATE (m)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "02_lambda.png", dpi=120)
    plt.close(fig)


def voxel(plt, ours, upstream, out):
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 8.0), sharex=True)
    for name, entry in ours["variants"].items():
        s = entry["series_seed0"]
        axes[0].plot(s["x"], s["leaf"], label=name.replace("_", " "))
        axes[1].plot(s["x"], s["points"], label=name.replace("_", " "))
        axes[2].plot(s["x"], s["ms_update"], lw=0.8, label=name.replace("_", " "))
    s = ours["variants"]["adaptive"]["series_seed0"]
    axes[1].plot(s["x"], s["setpoint"], "k--", lw=1.0, label="setpoint of the adaptive rule")
    if upstream:
        u = upstream["variants"]["adaptive"]["series_seed0"]
        keep = np.array(u["leaf"]) > 0          # the scan that seeds the upstream map has the leaf size 0
        axes[0].plot(np.array(u["x"])[keep], np.array(u["leaf"])[keep], "k:", lw=1.2, label="upstream program, adaptive")
        axes[1].plot(np.array(u["x"])[keep], np.array(u["points"])[keep], "k:", lw=1.2, label="upstream program, adaptive")
    for x in (4.0, 14.0):
        for axis in axes:
            axis.axvline(x, color="gray", lw=0.6)
    axes[0].set_ylabel("leaf size (m)")
    axes[1].set_ylabel("points in the update")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("update time (ms),\nour NumPy code")
    axes[2].set_xlabel("x of the sensor (m): room up to 4, passage up to 14, then the hall")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "03_voxelization.png", dpi=120)
    plt.close(fig)


def controller(plt, result, out):
    names = {"full": "scale and error (paper)", "no_scale": "error only", "no_error": "scale only",
             "fixed_min": "fixed, smallest gains", "fixed_max": "fixed, largest gains"}
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.0), sharex=True)
    t = np.arange(result["scans"]) * 0.1
    for key, label in names.items():
        entry = result["schedules"][key]
        axes[0].plot(t, entry["counts"], lw=0.9, label=f"{label}: IAE {entry['iae'] / 1e3:.1f}e3, overshoot {entry['overshoot']:.2f}")
        axes[1].plot(t, entry["leaf"], lw=0.9, label=label)
    axes[0].plot(t, result["schedules"]["full"]["setpoints"], "k--", lw=1.0, label="setpoint (paper rule)")
    axes[0].set_ylabel("points after voxelization")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("leaf size (m)")
    axes[1].set_xlabel("time (s): room, passage, hall, and back")
    for axis in axes:
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "04_controller.png", dpi=120)
    plt.close(fig)


def plant(plt, result, out):
    titles = {"room": "Scan in the 4 m room", "hall": "Scan in the 80 m hall"}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2))
    for axis, (name, entry) in zip(axes, result["scans"].items()):
        axis.plot(result["leaf"], entry["counts"], "o-", ms=2.5, lw=0.9, color="#3078db")
        axis.set_title(f"{titles[name]}: the count rises in {entry['rises']} of {len(result['leaf']) - 1} steps", fontsize=8)
        axis.set_xlabel("leaf size (m)")
        axis.set_ylabel("points after voxelization")
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "06_plant.png", dpi=120)
    plt.close(fig)


def search(plt, result, out):
    rules = list(result["rules"])
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.4))
    for axis, key, label in zip(axes, ("voxels_accessed_mean", "points_evaluated_mean", "ms_median"),
                                ("voxels opened for one query", "stored points compared for one query",
                                 f"time for {result['queries']} queries (ms)")):
        axis.bar(range(len(rules)), [result["rules"][r][key] for r in rules], color="C0")
        axis.set_xticks(range(len(rules)))
        axis.set_xticklabels([r.replace(" + ", "\n+ ").replace(" candidates", "\ncandidates") for r in rules], fontsize=7)
        axis.set_title(label, fontsize=8)
        axis.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "05_search.png", dpi=120)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default=str(HERE / "data" / "results.json"))
    parser.add_argument("--upstream", default=str(HERE / "data" / "upstream_results.json"))
    parser.add_argument("--out", default=str(HERE / "figures"))
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8})
    results = json.loads(Path(args.results).read_text())
    upstream = json.loads(Path(args.upstream).read_text()) if Path(args.upstream).exists() else {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if "corridor" in results:
        corridor(plt, results["corridor"], upstream.get("corridor"), out)
    if "lambda" in results and "corridor" in results:
        lambdas(plt, results["lambda"], results["corridor"], out)
    if "voxel" in results:
        voxel(plt, results["voxel"], upstream.get("voxel"), out)
    if "controller" in results:
        controller(plt, results["controller"], out)
    if "search" in results:
        search(plt, results["search"], out)
    if "plant" in results:
        plant(plt, results["plant"], out)
    print(f"saved the figures to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
