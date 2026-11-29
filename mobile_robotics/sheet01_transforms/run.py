"""Sheet 01: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet01_transforms/run.py                     # our solution
  pixi run --frozen -e pora python mobile_robotics/sheet01_transforms/run.py --target exercise   # your exercise.py
Without the private course copy, the parts with laserscan.dat are skipped; the synthetic parts still run.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402

BINS_DEG = np.arange(-90.0, 90.1, 15.0)


def plot_frames(m, H, path) -> dict:
    """Ex 1 with our example numbers: the two frames and the landmark, drawn in the global frame."""
    T1, T2 = m.se2(*H.EXAMPLE_X1), m.se2(*H.EXAMPLE_X2)
    lg = m.to_global(T1, H.EXAMPLE_L)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for T, name, color in ((np.eye(3), "global", "0.4"), (T1, "x1", "tab:blue"), (T2, "x2", "tab:orange")):
        o = T[:2, 2]
        for k, style in ((0, "-"), (1, "--")):
            ax.annotate("", xy=o + 0.8 * T[:2, k], xytext=o,
                        arrowprops=dict(arrowstyle="->", color=color, lw=2, linestyle=style))
        ax.text(o[0] + 0.1, o[1] - 0.35, name, color=color, fontsize=10)
    ax.plot(*lg, "*", color="tab:red", ms=14, label="landmark l")
    ax.set_xlim(-0.8, 5.0)
    ax.set_ylim(-0.8, 3.2)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x in the global frame [m]")
    ax.set_ylabel("y in the global frame [m]")
    ax.set_title("Ex 1: frames x1, x2 (solid arrow: own x axis, dashed: own y axis)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    T12 = m.relative(T1, T2)

    def r10(v):
        return [round(float(x), 10) + 0.0 for x in v]   # + 0.0 turns -0.0 into 0.0

    return {"x1": r10(H.EXAMPLE_X1), "x2": r10(H.EXAMPLE_X2), "l_in_x1": r10(H.EXAMPLE_L),
            "a_l_global": r10(lg), "b_l_back_in_x1": r10(m.to_local(T1, lg)),
            "c_T12_pose": r10([T12[0, 2], T12[1, 2], math.atan2(T12[1, 0], T12[0, 0])]),
            "d_l_in_x2": r10(m.landmark_in_frame2(T1, T2, H.EXAMPLE_L))}


def fence_study(m, H) -> dict:
    """Ex 2b on synthetic data: the opaque room and the fence of square posts (post 5 cm, centre distance 15 cm)."""
    r0, a0, _ = H.synthetic_scan(H.opaque_room(), (0.0, 0.0, 0.0))
    walls, n_room = H.fenced_room()
    r, a, hit = H.synthetic_scan(walls, (0.0, 0.0, 0.0))
    truth = H.passed_fence(r, a, hit, n_room)
    flags = m.see_through(r, a)
    deg = np.degrees(a)
    frac = [float(truth[(deg >= lo) & (deg < hi)].mean()) for lo, hi in zip(BINS_DEG[:-1], BINS_DEG[1:])]
    return {"opaque_room_flags": int(m.see_through(r0, a0).sum()), "fence_beams_passed": int(truth.sum()),
            "fence_flags": int(flags.sum()), "fence_true_flags": int((flags & truth).sum()),
            "fence_false_flags": int((flags & ~truth).sum()),
            "fence_cutoff_deg": math.degrees(math.atan(0.05 / (0.15 - 0.05))),
            "fence_pass_fraction_by_bin": frac, "_scan": (r, a, flags)}


def real_scan(m, H, out, suffix) -> dict:
    """Ex 2a, 2b, 2c on laserscan.dat (private copy)."""
    ranges = H.load_scan()
    angles = m.beam_angles(len(ranges))
    pts = m.scan_to_points(ranges, angles)
    flags = m.see_through(ranges, angles)
    T_wl = m.laser_in_world(H.ROBOT_POSE, H.LASER_MOUNT)
    laser_pose = (float(T_wl[0, 2]), float(T_wl[1, 2]), float(math.atan2(T_wl[1, 0], T_wl[0, 0])))
    world = m.points_to_world(pts, H.ROBOT_POSE, H.LASER_MOUNT)
    H.plot_scan_laser(pts, flags, out / f"sheet01_scan_laser{suffix}.png",
                      "Ex 2a, 2b: laserscan.dat in the laser frame (red: see-through beams)")
    H.plot_scan_world(world, flags, H.ROBOT_POSE, laser_pose, out / f"sheet01_scan_world{suffix}.png",
                      "Ex 2c: robot, laser and end points in the world frame")
    deg = np.degrees(angles)
    near = H.line_hits(pts, 1, 0.5, 0.15) & (pts[:, 0] < 8.0)          # the line y = 0.5 m of the laser frame
    wall7, wall87 = H.line_hits(pts, 1, 7.0, 0.15), H.line_hits(pts, 1, 8.7, 0.15)

    def count(mask, lo, hi):
        sel = (deg >= lo - 1e-9) & (deg <= hi + 1e-9)
        return [int((mask & sel).sum()), int(sel.sum())]

    def first_last(mask):
        return [round(float(deg[mask].min()), 1), round(float(deg[mask].max()), 1)]

    return {
        "n_beams": int(len(ranges)), "angle_step_deg": round(float(deg[1] - deg[0]), 6),
        "range_min": float(ranges.min()), "range_max": float(ranges.max()),
        "see_through_beams": int(flags.sum()), "see_through_angles_deg": first_last(flags),
        "see_through_by_max_gap": {str(g): int(m.see_through(ranges, angles, max_gap=g).sum())
                                   for g in (0.1, 0.2, 0.3, 0.5, 1.0)},
        "jumps_over_1m_between_neighbours": int((np.abs(np.diff(ranges)) > 1.0).sum()),
        "line_y0.5": {"angles_deg": first_last(near), "hits_3_to_22deg": count(near, 3.0, 22.0),
                      "hits_22.5_to_90deg": count(near, 22.5, 90.0)},
        "line_y7.0": {"angles_deg": first_last(wall7), "hits_40.5_to_60.5deg": count(wall7, 40.5, 60.5),
                      "hits_61_to_88deg": count(wall7, 61.0, 88.0)},
        "line_y8.7": {"angles_deg": first_last(wall87), "hits_61_to_88deg": count(wall87, 61.0, 88.0)},
        "laser_pose_world": list(laser_pose),
        "world_bbox": {"x": [round(float(world[:, 0].min()), 2), round(float(world[:, 0].max()), 2)],
                       "y": [round(float(world[:, 1].min()), 2), round(float(world[:, 1].max()), 2)]},
        "_flags": flags, "_deg": deg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    args = parser.parse_args()
    m = course.load(HERE, args.target)
    H = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE)
    suffix = "" if course.target_name(args.target) == "solution" else "_exercise"

    results = {"target": course.target_name(args.target)}
    results["ex1_example"] = plot_frames(m, H, out / f"sheet01_frames{suffix}.png")

    fence = fence_study(m, H)
    r, a, flags = fence.pop("_scan")
    seen = r < 30.0                                       # drop the beams that leave through the doorway
    H.plot_scan_laser(m.scan_to_points(r[seen], a[seen]), flags[seen], out / f"sheet01_fence_scan{suffix}.png",
                      "Synthetic room, fence of posts at y = 1 m (red: see-through)")
    results["ex2b_synthetic"] = fence

    real_fraction = None
    if course.have_private():
        real = real_scan(m, H, out, suffix)
        f, deg = real.pop("_flags"), real.pop("_deg")
        real_fraction = [float(f[(deg >= lo) & (deg < hi)].mean()) for lo, hi in zip(BINS_DEG[:-1], BINS_DEG[1:])]
        real["see_through_fraction_by_bin"] = real_fraction
        results["ex2_real_scan"] = real
    else:
        results["ex2_real_scan"] = None
    theory_deg = np.linspace(-90.0, 90.0, 721)
    theory = np.where(theory_deg > math.degrees(math.atan2(H.FENCE_Y, H.FENCE_X1)),
                      H.fence_open_fraction(np.radians(theory_deg)), 0.0)
    H.plot_see_through_by_angle(BINS_DEG, real_fraction, fence["fence_pass_fraction_by_bin"], theory_deg, theory,
                                out / f"sheet01_see_through_by_angle{suffix}.png")
    results["bins_deg"] = BINS_DEG.tolist()

    n, t_one, t_scan = m.sonar_scan_time(H.SONAR_OPENING_DEG, H.SONAR_MAX_RANGE, H.SPEED_OF_SOUND)
    results["deck04_sonar"] = {"sensors": n, "time_per_reading_s": t_one, "time_per_scan_s": t_scan,
                               "scan_time_with_rounded_reading_s": n * round(t_one, 2),
                               "robot_travel_during_one_scan_at_0.5mps_m": 0.5 * t_scan}
    results["pitfall_linspace_endpoint_string"] = {
        "endpoint='false' still ends at +pi/2": bool(np.isclose(
            np.linspace(-math.pi / 2, math.pi / 2, 361, endpoint="false")[-1], math.pi / 2))}

    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")
    ex1 = results["ex1_example"]
    print(f"Ex 1: l global {ex1['a_l_global']}, T12 pose {np.round(ex1['c_T12_pose'], 4).tolist()}, "
          f"l in x2 {np.round(ex1['d_l_in_x2'], 4).tolist()}")
    print(f"Ex 2b synthetic: opaque room {fence['opaque_room_flags']} flags; fence {fence['fence_true_flags']} of "
          f"{fence['fence_beams_passed']} passing beams flagged, {fence['fence_false_flags']} false flags")
    if results["ex2_real_scan"]:
        real = results["ex2_real_scan"]
        print(f"Ex 2 real scan: {real['n_beams']} beams, {real['see_through_beams']} see-through beams at "
              f"{real['see_through_angles_deg']} deg; laser at {np.round(real['laser_pose_world'], 4).tolist()}")
    print(f"Deck 04: {n} sonars, {t_one:.4f} s per reading, {t_scan:.4f} s per scan. "
          f"Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
