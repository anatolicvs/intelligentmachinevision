"""Print the result tables of the lesson as markdown, from the results file. Standard library only.

  python3 integrations/plain_slam/tables.py integrations/plain_slam/figures/plain_slam_results.json

Each cell of a statistics column is "mean ± half width of the 95 % interval (smallest to largest seed)".
"""

from __future__ import annotations

import json
import math
import sys


def cell(stat: dict, scale: float = 1.0, digits: int = 1) -> str:
    if not stat or stat.get("n", 0) == 0:
        return "no value"
    mean, lo, hi, ci = stat["mean"] * scale, stat["min"] * scale, stat["max"] * scale, stat["ci95"] * scale
    if stat["n"] == 1 or not math.isfinite(ci):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {ci:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


def lio_table(res: dict, names: list) -> list:
    rows = ["| Variant | Value | ATE RMSE [cm] | ATE minus base, same seed [cm] | RPE over 1 s [mm] | Rotation error [deg] | "
            "End error [% of path] | CPU for each scan [ms] | Diverged | Not converged (scans) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        v = res["variants"].get(name)
        if v is None:
            continue
        paired = cell(v["ate_rmse_minus_base"], 100) if v.get("ate_rmse_minus_base") else "base"
        rows.append(f"| `{name}` | {v['label']} | {cell(v['ate_rmse'], 100)} | {paired} | {cell(v['rpe_trans_rmse'], 1000)} | "
                    f"{cell(v['rot_err_mean_deg'], 1, 2)} | {cell(v['end_error_percent'], 1, 2)} | "
                    f"{cell(v['cpu_ms_per_scan_lio'])} | {v['diverged']} of {len(v['seeds'])} | {cell(v['not_converged'], 1, 0)} |")
    return rows


def slam_table(res: dict, names: list) -> list:
    rows = ["| Variant | Value | ATE RMSE of the SLAM pose [cm] | SLAM minus LIO, same run [cm] | "
            "ATE RMSE of the final keyframes [cm] | Keyframes | Loop edges | CPU of the SLAM node for each scan [ms] | Diverged |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        v = res["variants"].get(name)
        if v is None:
            continue
        rows.append(f"| `{name}` | {v['label']} | {cell(v['ate_rmse'], 100)} | {cell(v.get('ate_rmse_slam_minus_lio'), 100)} | "
                    f"{cell(v['graph_ate_rmse'], 100)} | {cell(v['keyframes'], 1, 0)} | {cell(v['loop_edges'], 1, 0)} | "
                    f"{cell(v['cpu_ms_per_scan_slam'])} | {v['diverged']} of {len(v['seeds'])} |")
    return rows


def serial_table(res: dict) -> list:
    rows = ["| Run | Scans used | ATE RMSE [cm] | Time from scan to pose [ms]: mean, median, p95, max | CPU LIO [ms for each scan] | "
            "CPU load LIO [% of one core] | CPU SLAM [ms for each scan] | Peak memory LIO, SLAM [MB] |",
            "|---|---|---|---|---|---|---|---|"]
    for key, run in res["serial"].items():
        est = run.get("slam_online") or run.get("lio") or {}
        lat = run.get("latency_ms") or {}
        cpu = run.get("cpu_ms_per_scan") or {}
        load = run.get("cpu_load_percent") or {}
        rss = run.get("peak_rss_mb") or {}
        lat_text = (f"{lat['mean']:.1f}, {lat['median']:.1f}, {lat['p95']:.1f}, {lat['max']:.1f}" if lat else "not measured")
        rows.append(f"| `{run.get('name', key)}` | {run.get('scans_used_by_lio')} of {run.get('scans_sent')} | "
                    f"{100 * est.get('ate_rmse', float('nan')):.2f} | {lat_text} | {cpu.get('lio', float('nan')):.1f} | "
                    f"{load.get('lio', float('nan')):.0f} | {cpu.get('slam', float('nan')):.1f} | "
                    f"{rss.get('lio', float('nan')):.0f}, {rss.get('slam', float('nan')):.0f} |")
    return rows


def main() -> int:
    res = json.load(open(sys.argv[1]))
    rig = res["rig"]
    print(f"Study: host {res['host']}, {res['workers']} workers, seeds {res['seeds']}, commit {res['node_commit'][:7]}, "
          f"{res['total_wall_s']:.0f} s. Rig: {rig['scans']} scans, {rig['imu_samples']} IMU samples, "
          f"{rig['duration_s']:.1f} s, {rig['path_length_m']:.1f} m, {rig['points_per_scan_mean']:.0f} points for each scan, "
          f"bag {rig['bag_bytes'] / 1e6:.0f} MB.\n")
    print("Serial runs (alone on the machine):\n")
    print("\n".join(serial_table(res)))
    print(f"\nRepeat check: {res['repeat_check']}\n")
    off = res["serial"]["base_a"].get("ate_rmse_by_time_offset", {})
    print("ATE of the base run for three pose times [cm]: " + ", ".join(f"{k} {100 * v:.2f}" for k, v in off.items()) + "\n")
    print("LIO variants:\n")
    lio = [n for n, v in res["variants"].items() if not v["slam"]]
    print("\n".join(lio_table(res, lio)))
    slam = [n for n, v in res["variants"].items() if v["slam"]]
    if slam:
        print("\nSLAM variants:\n")
        print("\n".join(slam_table(res, slam)))
    loc = res.get("localization") or {}
    if loc:
        print("\nLocalization, error in the map frame without a new alignment [cm]: "
              f"RMSE {cell(loc['absolute_error_rmse'], 100)}, largest {cell(loc['absolute_error_max'], 100)}, "
              f"last pose {cell(loc['absolute_error_last'], 100)}")
        m = loc["map_run"]
        print(f"Map run: {m['graph']}, PCD {m.get('slam_map_pcd')}")
    print("\nOther numbers:\n")
    for name, v in res["variants"].items():
        extra = f", SLAM map {cell(v['map_pcd_points'], 1e-6, 2)} million points, {cell(v['map_pcd_bytes'], 1e-6)} MB" if v["slam"] else ""
        print(f"- `{name}`: LIO map {cell(v['lio_map_points_mean'], 1e-3)} thousand points, {cell(v['lio_map_updates'], 1, 0)} updates, "
              f"latency in the pool {cell(v['latency_ms_mean'])} ms, peak memory LIO {cell(v['peak_rss_mb_lio'], 1, 0)} MB{extra}"
              + (f"; failures: {v['failures']}" if v["failures"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
