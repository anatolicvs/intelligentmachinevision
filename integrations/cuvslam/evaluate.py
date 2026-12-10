# SPDX-License-Identifier: Apache-2.0
"""Summarize the cuVSLAM runs of one job: the room study and the drone flights next to ViPE.

    python -m integrations.cuvslam.evaluate --runs $IMV_DATA/cuvslam/jobs/JOB \
        --vipe integrations/vipe/results/drone_vipe_videos.json --out integrations/cuvslam/results

Writes OUT/cuvslam_room.json and OUT/cuvslam_drone.json (each cell: mean, 95 % t interval, median, n; and every run),
and prints the tables of the README. Each cell takes the mean over seeds (room) or flights (drone).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

from integrations.vipe.drone.gt_metrics import t_interval

ROOM_CONDITIONS = ("rich", "sparse", "fast2x", "fast3x", "light", "blur")
ROOM_MODES = ("imu", "mono", "stereo", "inertial", "slam")
DRONE_MOTIONS = ("ppo", "forward", "sideways", "yaw", "hover")
VARIANTS = ("plain", "textured")


PRIVATE_KEYS = ("host",)  # the name of the compute node stays in the job folder, not in results/


def read_jsonl(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    runs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [{k: v for k, v in r.items() if k not in PRIVATE_KEYS} for r in runs]


def ate_of(rec: dict) -> float:
    """The headline error: SE(3) ATE for metric modes, Sim(3) ATE for mono (its scale is free)."""
    key = "ate_sim3_m" if rec.get("mode") == "mono" else "ate_se3_m"
    return rec.get(key, float("nan"))


def cell(records: list[dict], getter) -> dict:
    return t_interval([getter(r) for r in records])


def fmt(c: dict, scale: float = 1.0, digits: int = 1, unit: str = "", empty: str = "no run") -> str:
    if c["n"] == 0 or not math.isfinite(c["mean"]):
        return empty
    if c["n"] == 1 or not math.isfinite(c["lo"]):
        return f"{c['mean'] * scale:.{digits}f}{unit}"
    return f"{c['mean'] * scale:.{digits}f}{unit} [{c['lo'] * scale:.{digits}f}, {c['hi'] * scale:.{digits}f}]"


def summarize_room(runs: list[dict]) -> dict:
    out = {}
    for cond in ROOM_CONDITIONS:
        for mode in ROOM_MODES:
            recs = [r for r in runs if r["mode"] == mode and r["sequence"].startswith(cond + "-")]
            if not recs:
                continue
            ok = [r for r in recs if "error" not in r]
            out[f"{cond}/{mode}"] = {
                "runs": len(recs), "errors": len(recs) - len(ok),
                "tracked_frac": cell(ok, lambda r: r["tracked_frac"]),
                "full_track": sum(r["tracked_frac"] == 1.0 and r["runs"] == 1 for r in ok),
                "ate_m": cell(ok, ate_of),
                "drift_pct": cell(ok, lambda r: r.get("drift_pct", float("nan"))),
                "rpe_trans_m": cell(ok, lambda r: r.get("rpe_trans_m", float("nan"))),
                "scale_ratio": cell(ok, lambda r: r.get("scale_ratio", float("nan"))),
                "gt_path_m": cell(ok, lambda r: r.get("gt_path_m", float("nan"))),
                "ms_mean": cell(ok, lambda r: r["ms_mean"]),
            }
    return out


def summarize_drone(runs: list[dict], vipe: list[dict]) -> dict:
    vipe_by_name = {v["name"]: v for v in vipe}
    out = {}
    for motion in DRONE_MOTIONS:
        for variant in VARIANTS:
            prefix = f"{variant}-{motion}-"
            row = {}
            for mode in ("mono", "stereo", "slam"):
                recs = [r for r in runs if r["mode"] == mode and r["sequence"].startswith(prefix) and "error" not in r]
                row[mode] = {"n": len(recs), "ate_se3_m": cell(recs, lambda r: r.get("ate_se3_m", float("nan"))),
                             "ate_sim3_m": cell(recs, lambda r: r.get("ate_sim3_m", float("nan"))),
                             "scale_ratio": cell(recs, lambda r: r.get("scale_ratio", float("nan"))),
                             "tracked_frac": cell(recs, lambda r: r["tracked_frac"]),
                             "full_track": sum(r["tracked_frac"] == 1.0 and r["runs"] == 1 for r in recs),
                             "ms_mean": cell(recs, lambda r: r["ms_mean"])}
            names = sorted({r["sequence"] for r in runs if r["sequence"].startswith(prefix)})
            dense = [vipe_by_name[n]["dense"] for n in names if n in vipe_by_name and vipe_by_name[n]["dense"].get("ok")]
            row["vipe_dense"] = {"n": len(dense), "ate_se3_m": cell(dense, lambda d: d.get("ate_se3_m", float("nan"))),
                                 "ate_sim3_m": cell(dense, lambda d: d.get("ate_sim3_m", float("nan"))),
                                 "ms_per_frame": cell(dense, lambda d: 1e3 / d["frames_per_s"] if d.get("frames_per_s")
                                                      else float("nan"))}
            gtk = [vipe_by_name[n]["gtK"] for n in names if n in vipe_by_name and vipe_by_name[n]["gtK"].get("ok")]
            row["vipe_gtK"] = {"n": len(gtk), "ate_sim3_m": cell(gtk, lambda d: d.get("ate_sim3_m", float("nan"))),
                               "ate_se3_m": cell(gtk, lambda d: d.get("ate_se3_m", float("nan")))}
            out[f"{motion}/{variant}"] = row
    return out


def median_range(values: list[float], scale: float = 1.0, digits: int = 1) -> str:
    """Median and range: 5 seeds with a heavy tail (one diverged run) make a mean and a t interval useless."""
    x = sorted(v * scale for v in values if v is not None and math.isfinite(v))
    if not x:
        return "no run"
    med = x[len(x) // 2] if len(x) % 2 else 0.5 * (x[len(x) // 2 - 1] + x[len(x) // 2])
    return f"{med:.{digits}f} ({x[0]:.{digits}f} to {x[-1]:.{digits}f})"


def room_table(summary: dict, runs: list[dict]) -> str:
    lines = ["| Condition | Path | Mode | Runs without a loss | ATE in cm, median (range) | Drift in % of the path, median |",
             "|---|---|---|---|---|---|"]
    for key, c in summary.items():
        cond, mode = key.split("/")
        recs = [r for r in runs if r["mode"] == mode and r["sequence"].startswith(cond + "-") and "error" not in r]
        ate = median_range([ate_of(r) for r in recs], 100, 1) + (" Sim(3)" if mode == "mono" else "")
        drift = median_range([r.get("drift_pct", float("nan")) for r in recs], 1, 2).split(" (")[0]
        lines.append(f"| {cond} | {c['gt_path_m']['mean']:.0f} m | {mode} | {c['full_track']}/{c['runs']} | {ate} | "
                     f"{drift} |")
    return "\n".join(lines)


def drone_table(summary: dict) -> str:
    lines = ["| Motion | Scene | cuVSLAM stereo, SE(3) ATE | cuVSLAM mono, Sim(3) ATE | ViPE `gtK`, Sim(3) ATE | "
             "ViPE `dense`, Sim(3) ATE | ViPE `dense`, SE(3) ATE | Stereo runs without a loss |",
             "|---|---|---|---|---|---|---|---|"]
    for key, row in summary.items():
        motion, variant = key.split("/")
        lines.append(f"| {motion} | {variant} | {fmt(row['stereo']['ate_se3_m'], 100, 2, ' cm')} | "
                     f"{fmt(row['mono']['ate_sim3_m'], 100, 1, ' cm', 'no path')} | {fmt(row['vipe_gtK']['ate_sim3_m'], 100, 1, ' cm', 'no path')} | "
                     f"{fmt(row['vipe_dense']['ate_sim3_m'], 100, 1, ' cm', 'no path')} | {fmt(row['vipe_dense']['ate_se3_m'], 100, 1, ' cm')} | "
                     f"{row['stereo']['full_track']}/{row['stereo']['n']} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=pathlib.Path, required=True, help="job folder with runs_room.jsonl, runs_drone.jsonl")
    ap.add_argument("--vipe", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--euroc", type=pathlib.Path, help="runs_euroc.jsonl of an euroc stage, if not in --runs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    job = args.runs.name
    gpu = (args.runs / "gpu.txt").read_text().strip().splitlines() if (args.runs / "gpu.txt").exists() else []
    room_runs = read_jsonl(args.runs / "runs_room.jsonl")
    drone_runs = read_jsonl(args.runs / "runs_drone.jsonl")
    if room_runs:
        room = summarize_room(room_runs)
        (args.out / "cuvslam_room.json").write_text(json.dumps({"job": job, "gpus": gpu, "summary": room,
                                                                "runs": room_runs}, indent=1))
        print(room_table(room, room_runs), "\n")
    if drone_runs:
        vipe = json.loads(args.vipe.read_text())["vipe"]
        drone = summarize_drone(drone_runs, vipe)
        (args.out / "cuvslam_drone.json").write_text(json.dumps({"job": job, "gpus": gpu, "summary": drone,
                                                                 "runs": drone_runs}, indent=1))
        print(drone_table(drone), "\n")
    euroc_file = args.euroc or args.runs / "runs_euroc.jsonl"
    euroc_runs = read_jsonl(euroc_file)
    if euroc_runs:
        (args.out / "cuvslam_euroc.json").write_text(json.dumps({"job": euroc_file.parent.name, "runs": euroc_runs},
                                                                indent=1))
        print("| Sequence | Path | Mode | SE(3) ATE | Time per frame |\n|---|---|---|---|---|")
        for r in euroc_runs:
            print(f"| {r['sequence']} | {r['gt_path_m']:.1f} m | {r['mode']} | {100 * r['ate_se3_m']:.1f} cm | "
                  f"{r['ms_mean']:.2f} ms |")


if __name__ == "__main__":
    main()
