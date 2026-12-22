# SPDX-License-Identifier: Apache-2.0
"""Markdown tables of the README from results/stereo_vo_{drone,room}.json (own code).

    python -m integrations.stereo_vo.report            # prints every table of the README

Drone cells: the mean over the 16 flights of a cell with its 95 % Student t interval, as in the cuVSLAM lesson.
Room cells: the median over 20 seeds, then the smallest and the largest value, as in the cuVSLAM lesson.
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
COLUMNS = (("twin_vo_ba", "twin_vo"), ("twin_vo_pnp", "twin_vo, PnP only"), ("twin_vo_ba_f500", "twin_vo, 500 factors"),
           ("twin_vo_ros", "twin_vo, ROS 2"),
           ("numpy_vo_ba", "NumPy VO"), ("numpy_vo_pnp", "NumPy VO, PnP only"),
           ("numpy_vo_ba_f1000", "NumPy VO, 1000 factors"), ("cuvslam_stereo", "cuVSLAM stereo"))


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"stereo_vo_{name}.json").read_text())


def mean_ci(c: dict, scale: float, digits: int) -> str:
    if not c or c["n"] == 0 or not math.isfinite(c["mean"]):
        return "no run"
    if c["n"] == 1 or not math.isfinite(c["lo"]):
        return f"{c['mean'] * scale:.{digits}f}"
    return f"{c['mean'] * scale:.{digits}f} [{c['lo'] * scale:.{digits}f}, {c['hi'] * scale:.{digits}f}]"


def median_range(values, scale: float, digits: int, lost: int = 0) -> str:
    v = np.array([x for x in values if x is not None and math.isfinite(x)]) * scale
    tail = f"; {lost} lost" if lost else ""
    if len(v) == 0:
        return f"no score{tail}"
    return f"{np.median(v):.{digits}f} ({v.min():.{digits}f} to {v.max():.{digits}f}){tail}"


def drone_table(res: dict, key: str = "ate_se3_m", scale: float = 100.0, digits: int = 2,
                skip: tuple[str, ...] = ("numpy_vo_ba_f1000",)) -> str:
    """One row for each motion and scene. A diverged run has no score; the cell says how many there were."""
    cols = [(m, t) for m, t in COLUMNS if m not in skip and any(m in per for per in res["summary"].values())]
    lines = ["| Motion | Scene | " + " | ".join(t for _, t in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for cell, per in res["summary"].items():
        if cell == "all":
            continue
        motion, scene = cell.split("/")
        row = []
        for m, _ in cols:
            e = per.get(m, {})
            lost = e.get("diverged", 0)
            row.append(mean_ci(e.get(key), scale, digits) + (f"; {lost} lost" if lost else ""))
        lines.append(f"| {motion} | {scene} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def median_table(res: dict, key: str, scale: float, digits: int, first: str) -> str:
    cols = [(m, t) for m, t in COLUMNS if any(r["method"] == m for r in res["runs"])]
    cells = [c for c in res["summary"] if c != "all"]
    lines = [f"| {first} | " + " | ".join(t for _, t in cols) + " |", "|---|" + "---|" * len(cols)]
    for cell in cells + ["all"]:
        row = []
        for m, _ in cols:
            recs = [r for r in res["runs"] if r["method"] == m and (cell == "all" or r["cell"] == cell)]
            vals = [r.get(key, float("nan")) for r in recs]
            row.append(median_range(vals, scale, digits, sum(bool(r.get("diverged")) for r in recs)))
        lines.append(f"| {cell} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def counts(res: dict) -> str:
    lines = ["| Runs | Number | PnP failures | Window restarts | Frames dropped | ms per frame (median) |", "|---|---|---|---|---|---|"]
    for k, e in res["logs"].items():
        lines.append(f"| `{k}` | {e['runs']} | {e.get('pnp_failed_sum', '')} | {e.get('restarts_sum', '')} | "
                     f"{e.get('dropped_sum', '')} | {e.get('ms_per_frame_median', float('nan')):.1f} |")
    return "\n".join(lines)


def main() -> None:
    for name in ("drone", "room"):
        path = HERE / "results" / f"stereo_vo_{name}.json"
        if not path.exists():
            continue
        res = load(name)
        print(f"## {name}: job {res['job']}, twin_vo {res['twin_vo_commit']}, cuVSLAM check {res['cuvslam_check']}\n")
        if name == "drone":
            print("ATE SE(3), cm\n\n" + drone_table(res) + "\n")
            print("RPE over 5 frames without a scale fit, mm\n\n" + drone_table(res, "rpe_metric_m", 1000.0, 2) + "\n")
            print("Path length estimate / truth\n\n" + drone_table(res, "scale_ratio", 1.0, 4) + "\n")
        else:
            print("ATE SE(3), cm\n\n" + median_table(res, "ate_se3_m", 100.0, 1, "Condition") + "\n")
            print("End-point error, cm\n\n" + median_table(res, "end_m", 100.0, 1, "Condition") + "\n")
            print("RPE over 5 frames without a scale fit, mm\n\n" + median_table(res, "rpe_metric_m", 1000.0, 2, "Condition") + "\n")
            print("Path length estimate / truth\n\n" + median_table(res, "scale_ratio", 1.0, 4, "Condition") + "\n")
        print("Run logs\n\n" + counts(res) + "\n")


if __name__ == "__main__":
    main()
