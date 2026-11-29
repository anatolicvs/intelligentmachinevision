"""Figures of the lesson, from the results file and the run directories of one study.

  pixi run --frozen -e ros python -m integrations.plain_slam.plots \
      --runs /data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/runs/JOBID \
      --results integrations/plain_slam/figures/plain_slam_results.json --out integrations/plain_slam/figures
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

from . import metrics, scene  # noqa: E402

BLUE, ORANGE, GREEN, RED, GRAY, PURPLE = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7f7f7f", "#9467bd"


def load(runs: pathlib.Path, name: str):
    path = runs / "runs" / name / "run.npz"
    return np.load(path) if path.is_file() else None


def draw_plan(ax) -> None:
    """Top view of the scene: walls and furniture as outlines, pillars as circles."""
    for prim in scene.scene_primitives():
        if prim.name in ("ceiling",) or prim.name.startswith("beam") or prim.name.endswith("_top"):
            continue
        x, y = prim.pos[0], prim.pos[1]
        if prim.kind == "cylinder":
            ax.add_patch(Circle((x, y), prim.size[0], facecolor="0.75", edgecolor="0.4", lw=0.5))
        else:
            hx, hy = prim.size[0], prim.size[1]
            c, s = math.cos(prim.yaw), math.sin(prim.yaw)
            corners = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
            ax.add_patch(Polygon(corners, closed=True, facecolor="0.85", edgecolor="0.4", lw=0.5))
    ax.set_aspect("equal")
    ax.set_xlim(-17.0, 17.0)
    ax.set_ylim(-11.0, 11.0)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def common_frame(lio_run):
    """Rigid transform of the odometry frame of a run into the world (fit of the LIO path to the truth)."""
    return metrics.rigid_align(lio_run["lio_p"], lio_run["truth_p"])


def fig_scene(runs, out, res) -> None:
    base = load(runs, "serial_base_a")
    if base is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    rot, trans = common_frame(base)
    for ax in axes:
        draw_plan(ax)
        ax.plot(base["truth_all_p"][:, 0], base["truth_all_p"][:, 1], color="k", lw=1.0, label="truth")
        ax.plot(*base["truth_p"][0, :2], "k^", ms=8)
    lio_w = base["lio_p"] @ rot.T + trans
    axes[0].plot(lio_w[:, 0], lio_w[:, 1], color=BLUE, lw=1.0, ls="--", label="LIO estimate")
    ate = res["serial"]["base_a"]["lio"]["ate_rmse"]
    axes[0].set_title(f"LIO, upstream defaults: ATE RMSE {100 * ate:.1f} cm on {res['rig']['path_length_m']:.0f} m")
    bad = load(runs, "serial_slam_default")
    good = load(runs, "serial_slam_err0.2")
    if bad is not None and "slam_p" in bad:
        r2, t2 = common_frame(bad)
        w = bad["slam_p"] @ r2.T + t2
        axes[1].plot(w[:, 0], w[:, 1], color=RED, lw=0.9, label="SLAM, upstream defaults")
    if good is not None and "slam_p" in good:
        r3, t3 = common_frame(good)
        w = good["slam_p"] @ r3.T + t3
        axes[1].plot(w[:, 0], w[:, 1], color=GREEN, lw=1.0, ls="--", label="SLAM, error_average_th 0.2")
    axes[1].set_xlim(-30, 30)
    axes[1].set_ylim(-20, 20)
    axes[1].set_title("SLAM node on the same bag (seed 0), map frame = LIO frame at the start")
    for ax in axes:
        ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "01_scene_and_trajectories.png", dpi=140)
    plt.close(fig)


def fig_error_time(runs, out, res) -> None:
    base = load(runs, "serial_base_a")
    if base is None:
        return
    fig, ax = plt.subplots(figsize=(11, 4.6))
    t0 = base["t"][0]
    ax.semilogy(base["t"] - t0, np.maximum(base["lio_start_err"], 1e-4), color=BLUE, label="LIO (start aligned)")
    for name, color, label in (("serial_slam_default", RED, "SLAM, upstream defaults"),
                               ("serial_slam_err0.2", GREEN, "SLAM, error_average_th 0.2")):
        run = load(runs, name)
        if run is not None and "slam_start_err" in run:
            ax.semilogy(run["slam_t"] - t0, np.maximum(run["slam_start_err"], 1e-4), color=color, label=label)
    path = res["rig"]["path"]
    lap = 2.0 * math.pi / path["theta_rate"]
    for k in (1, 2):
        ax.axvline(path["t_rest"] + 0.5 * path["t_ramp"] + k * lap - 1.0, color=GRAY, ls=":", lw=1)
    ax.text(path["t_rest"] + 0.5 * path["t_ramp"] + lap - 0.5, 2e-4, "lap 1 done", fontsize=8, color=GRAY)
    ax.set_xlabel("time after the first used scan [s]")
    ax.set_ylabel("position error [m], first pose aligned")
    ax.set_ylim(1e-4, 1e2)
    ax.grid(True, which="both", alpha=0.3)
    bad = load(runs, "serial_slam_default")
    if bad is not None and "loop_history_t" in bad:
        ax2 = ax.twinx()
        ax2.step(bad["loop_history_t"] - t0, bad["loop_history_n"], color=RED, alpha=0.35, where="post")
        ax2.set_ylabel("accepted loop edges, upstream defaults", color=RED)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Drift of the LIO and the effect of the pose graph (seed 0, serial runs)")
    fig.tight_layout()
    fig.savefig(out / "02_error_over_time.png", dpi=140)
    plt.close(fig)


def seed_values(res, name, path):
    block = res["variants"].get(name)
    if block is None:
        return []
    vals = []
    for run in block["runs"]:
        node = run
        for key in path.split("."):
            node = node.get(key) if isinstance(node, dict) else None
            if node is None:
                break
        if node is not None and math.isfinite(node):
            vals.append(node)
    return vals


def scatter_group(ax, res, names, labels, path, scale=1.0, color=BLUE, log=False):
    xs = np.arange(len(names))
    for x, name in zip(xs, names):
        vals = np.array(seed_values(res, name, path)) * scale
        if len(vals) == 0:
            continue
        ax.plot(np.full(len(vals), x) + np.linspace(-0.08, 0.08, len(vals)), vals, "o", color=color, ms=4, alpha=0.6)
        s = metrics.summary(vals)
        err = s["ci95"] if math.isfinite(s["ci95"]) else 0.0
        ax.errorbar([x], [s["mean"]], yerr=[err], fmt="_", color="k", ms=14, capsize=4, lw=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.grid(True, axis="y", alpha=0.3, which="both")


def fig_noise(out, res) -> None:
    v = res["variants"]
    if "imu_x5" not in v:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    imu = [n for n in ("imu_x0", "base", "imu_x5", "imu_x25") if n in v]
    rng = [n for n in ("range_0mm", "base", "range_30mm", "range_100mm") if n in v]
    imu_l = [{"imu_x0": "0", "base": "1", "imu_x5": "5", "imu_x25": "25"}[n] for n in imu]
    rng_l = [{"range_0mm": "0", "base": "10", "range_30mm": "30", "range_100mm": "100"}[n] for n in rng]
    scatter_group(axes[0, 0], res, imu, imu_l, "lio.ate_rmse", 100.0)
    axes[0, 0].set_ylabel("ATE RMSE [cm]")
    axes[0, 0].set_title("IMU errors (factor on noise and bias)")
    scatter_group(axes[1, 0], res, imu, imu_l, "lio.rpe_trans_rmse", 1000.0, ORANGE)
    axes[1, 0].set_ylabel("RPE over 1 s [mm]")
    axes[1, 0].set_xlabel("IMU error factor")
    scatter_group(axes[0, 1], res, rng, rng_l, "lio.ate_rmse", 100.0)
    axes[0, 1].set_title("LiDAR range noise")
    scatter_group(axes[1, 1], res, rng, rng_l, "lio.rpe_trans_rmse", 1000.0, ORANGE)
    axes[1, 1].set_xlabel("range noise sigma [mm]")
    for ax in axes.ravel():
        ax.set_ylim(bottom=0.0)
    fig.suptitle("LIO error against the sensor noise: dots = seeds, bar = mean with 95 % interval", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "03_noise_ablations.png", dpi=140)
    plt.close(fig)


def fig_voxel(out, res) -> None:
    v = res["variants"]
    names = [n for n in ("voxel_0.05", "base", "voxel_0.2", "voxel_0.4", "voxel_0.05_points_50000", "points_50000", "loose") if n in v]
    if len(names) < 2:
        return
    labels = [{"voxel_0.05": "0.05", "base": "0.1\n(default)", "voxel_0.2": "0.2", "voxel_0.4": "0.4",
               "voxel_0.05_points_50000": "0.05\ncap 50000", "points_50000": "0.1\ncap 50000", "loose": "0.1\nloose"}[n]
              for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    scatter_group(axes[0], res, names, labels, "lio.ate_rmse", 100.0, log=True)
    axes[0].set_ylabel("ATE RMSE [cm], log scale")
    scatter_group(axes[1], res, names, labels, "lio.rpe_trans_rmse", 1000.0, ORANGE, log=True)
    axes[1].set_ylabel("RPE over 1 s [mm], log scale")
    scatter_group(axes[2], res, names, labels, "cpu_ms_per_scan.lio", 1.0, GREEN)
    axes[2].set_ylabel("CPU time of the LIO node for each scan [ms]")
    axes[2].set_ylim(bottom=0.0)
    for ax in axes:
        ax.set_xlabel("scan_cloud_preprocess.filter_size [m]")
    fig.suptitle("One parameter of the node: the voxel size of the scan filter. Also: the cap of 10,000 point pairs lifted, "
                 "and loose coupling.", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "04_voxel_and_coupling.png", dpi=140)
    plt.close(fig)


def fig_loop(out, res) -> None:
    v = res["variants"]
    names = [n for n in ("slam_noloop", "slam_default", "slam_err0.5", "slam_err0.3", "slam_err0.2", "slam_err0.1") if n in v]
    if len(names) < 2:
        return
    labels = [{"slam_noloop": "off", "slam_default": "1.0\n(default)", "slam_err0.5": "0.5", "slam_err0.3": "0.3",
               "slam_err0.2": "0.2", "slam_err0.1": "0.1"}[n] for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    scatter_group(axes[0], res, names, labels, "slam_online.ate_rmse", 100.0, RED, log=True)
    lio = [x * 100.0 for n in names for x in seed_values(res, n, "lio_on_slam_scans.ate_rmse")]
    if lio:
        axes[0].axhline(np.mean(lio), color=BLUE, ls="--", lw=1, label="LIO alone (mean)")
        axes[0].legend(fontsize=8)
    axes[0].set_ylabel("ATE RMSE of the SLAM pose [cm], log scale")
    scatter_group(axes[1], res, names, labels, "graph.loop_edges", 1.0, PURPLE)
    axes[1].set_ylabel("accepted loop edges")
    scatter_group(axes[2], res, names, labels, "cpu_ms_per_scan.slam", 1.0, GREEN)
    axes[2].set_ylabel("CPU time of the SLAM node for each scan [ms]")
    for ax in axes:
        ax.set_xlabel("loop_closure.error_average_th [m]")
    fig.suptitle("Loop closure: off, upstream defaults, and a stricter acceptance threshold (dots = seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "05_loop_closure.png", dpi=140)
    plt.close(fig)


def fig_timing(runs, out, res) -> None:
    base = load(runs, "serial_base_a")
    if base is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    lat = base["latency"] * 1e3
    lat = lat[np.isfinite(lat)]
    axes[0].hist(lat, bins=60, color=BLUE)
    period = 1e3 / res["rig"]["lidar"]["rate"]
    axes[0].axvline(period, color=RED, ls="--", label=f"scan period {period:.0f} ms")
    axes[0].set_xlabel("time from the scan message to the pose message [ms]")
    axes[0].set_ylabel("scans")
    axes[0].legend(fontsize=8)
    axes[0].set_title("LIO, serial run, seed 0")
    axes[1].plot(base["t"] - base["t"][0], lat if len(lat) == len(base["t"]) else np.interp(np.arange(len(base["t"])), np.arange(len(lat)), lat),
                 color=BLUE, lw=0.6)
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("ms for each scan")
    axes[1].set_title("The same run over time")
    off = res["serial"]["base_a"].get("ate_rmse_by_time_offset") or {}
    keys = ["scan_start", "scan_middle", "scan_end"]
    axes[2].bar(range(3), [100.0 * off.get(k, float("nan")) for k in keys], color=[GRAY, GRAY, GREEN])
    axes[2].set_xticks(range(3))
    axes[2].set_xticklabels(["start of scan\n(header stamp)", "middle", "end of scan"])
    axes[2].set_ylabel("ATE RMSE [cm]")
    axes[2].set_title("Which time does a pose belong to?")
    fig.tight_layout()
    fig.savefig(out / "06_timing_and_pose_time.png", dpi=140)
    plt.close(fig)


def fig_localization(runs, out, res) -> None:
    base = load(runs, "serial_base_a")
    loc = load(runs, "localize_seed0")
    ring = load(runs, "ring1_seed0")
    if base is None or (loc is None and ring is None):
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    t0 = base["t"][0]
    axes[0].plot(base["t"] - t0, 100.0 * base["lio_start_err"], color=BLUE, label="LIO (odometry): drift")
    if loc is not None:
        axes[0].plot(loc["t"] - t0, 100.0 * loc["lio_start_err"], color=GREEN, label="LIO node as localizer in a saved map")
    axes[0].set_xlabel("time [s]")
    axes[0].set_ylabel("position error [cm], first pose aligned")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("Odometry drifts, map-based localization does not (seed 0)")
    axes[1].semilogy(base["t"] - t0, np.maximum(base["lio_start_err"], 1e-4), color=BLUE, label="32 rings")
    if ring is not None:
        axes[1].semilogy(ring["t"] - ring["t"][0], np.maximum(ring["lio_start_err"], 1e-4), color=RED, label="1 ring (2D scanner)")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("position error [m], log scale")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].set_title("The same node with a one-ring LiDAR (seed 0)")
    fig.tight_layout()
    fig.savefig(out / "07_localization_and_one_ring.png", dpi=140)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=pathlib.Path, required=True, help="directory of the study (holds runs/)")
    parser.add_argument("--results", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    res = json.loads(args.results.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    fig_scene(args.runs, args.out, res)
    fig_error_time(args.runs, args.out, res)
    fig_noise(args.out, res)
    fig_voxel(args.out, res)
    fig_loop(args.out, res)
    fig_timing(args.runs, args.out, res)
    fig_localization(args.runs, args.out, res)
    made = sorted(p.name for p in args.out.glob("0*.png"))
    print(f"[plain_slam_plots] wrote {len(made)} figures to {args.out}: {', '.join(made)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
