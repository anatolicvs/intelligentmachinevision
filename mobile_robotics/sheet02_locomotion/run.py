"""Sheet 02: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet02_locomotion/run.py                     # our solution
  pixi run --frozen -e pora python mobile_robotics/sheet02_locomotion/run.py --target exercise   # your exercise.py
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402

PLAN_U = (0.0, 0.125, 0.25, 0.375, 0.5)


def ex1(m, H, out, suffix) -> dict:
    L, v, d = H.L_SHEET, H.V_MAX, H.D
    paths, plans = {}, {}
    for u in PLAN_U:
        cmds = m.two_arc_commands(u, d, v, L)
        paths[f"2 half circles, u = {u:g} m"] = H.trace(m.diffdrive, H.START, cmds, L)[:, :2]
        end = m.apply_commands(H.START, cmds, L)[-1]
        plans[f"two_arcs_u{u:g}"] = {"commands": [[round(c, 6) + 0.0 for c in cmd] for cmd in cmds],
                                    "length_m": m.path_length(cmds), "duration_s": sum(c[2] for c in cmds),
                                    "goal_error_m": H.pose_error(end, H.GOAL)[0]}
    tdt = m.turn_drive_turn_commands(d, v, L)
    paths["turn, drive, turn"] = H.trace(m.diffdrive, H.START, tdt, L)[:, :2]
    end = m.apply_commands(H.START, tdt, L)[-1]
    plans["turn_drive_turn"] = {
        "commands": [[round(c, 6) + 0.0 for c in cmd] for cmd in tdt], "length_m": m.path_length(tdt),
        "duration_s": sum(c[2] for c in tdt), "goal_error_m": H.pose_error(end, H.GOAL)[0],
        "wheel_travel_m": [sum(abs(c[0]) * c[2] for c in tdt), sum(abs(c[1]) * c[2] for c in tdt)]}
    H.plot_plans(paths, out / f"sheet02_plans{suffix}.png")

    us = np.linspace(-0.25, 0.75, 101)
    lengths, errors = [], []
    for u in us:
        cmds = m.two_arc_commands(float(u), d, v, L)
        lengths.append(m.path_length(cmds))
        errors.append(H.pose_error(m.apply_commands(H.START, cmds, L)[-1], H.GOAL)[0])
    lengths = np.array(lengths)
    H.plot_length_vs_u(us, lengths, out / f"sheet02_length_vs_u{suffix}.png")
    shortest = np.isclose(lengths, lengths.min(), atol=1e-9)
    return {"plans": plans, "sweep_u_min": float(us[0]), "sweep_u_max": float(us[-1]), "sweep_points": len(us),
            "sweep_min_length_m": float(lengths.min()), "pi_over_4": math.pi / 4,
            "sweep_u_range_with_min_length": [float(us[shortest].min()), float(us[shortest].max())],
            "sweep_max_goal_error_m": float(max(errors))}


def near_straight(m, H) -> dict:
    """Ex 2a trap: v_r - v_l tiny. Error of your diffdrive and of the ICC form with an exact == test, against SciPy."""
    start, out = (1.3, 2.1, 1.0), {}
    for dv in (1e-6, 1e-9, 1e-11, 1e-13):
        ref = H.ode_reference(*start, 0.3, 0.3 + dv, 3.0, H.L_SHEET)
        out[f"{dv:g}"] = {
            "ours_m": H.pose_error(m.diffdrive(*start, 0.3, 0.3 + dv, 3.0, H.L_SHEET), ref)[0],
            "icc_exact_equality_m": H.pose_error(H.icc_form_exact_equality(*start, 0.3, 0.3 + dv, 3.0, H.L_SHEET),
                                                 ref)[0]}
    return {"start": list(start), "v_l_mps": 0.3, "t_s": 3.0, "error_by_v_r_minus_v_l": out}


def ex2(m, H, out, suffix) -> dict:
    L = H.L_SHEET
    poses = m.apply_commands(H.SEQUENCE_START, H.COMMANDS, L)
    H.plot_sequence(H.trace(m.diffdrive, H.SEQUENCE_START, H.COMMANDS, L), poses, out / f"sheet02_sequence{suffix}.png")
    diff = [H.pose_error(p, q) for p, q in zip(poses[1:], H.OFFICIAL_POSES)]
    return {"poses": [[round(float(c), 6) for c in p] for p in poses], "official": [list(p) for p in H.OFFICIAL_POSES],
            "max_position_difference_m": max(e[0] for e in diff), "max_heading_difference_rad": max(e[1] for e in diff)}


def euler_study(m, H, out, suffix) -> dict:
    L = H.L_SHEET
    exact = m.apply_commands(H.SEQUENCE_START, H.COMMANDS, L)[-1]
    eul, mid = [], []
    for dt in H.EULER_STEPS:
        pe = pm = H.SEQUENCE_START
        for v_l, v_r, t in H.COMMANDS:
            pe = m.euler_diffdrive(*pe, v_l, v_r, t, L, dt)
            pm = H.midpoint_diffdrive(*pm, v_l, v_r, t, L, dt)
        eul.append(H.pose_error(pe, exact)[0])
        mid.append(H.pose_error(pm, exact)[0])
    H.plot_euler(H.EULER_STEPS, eul, mid, out / f"sheet02_euler{suffix}.png")
    slope_e = float(np.polyfit(np.log(H.EULER_STEPS), np.log(eul), 1)[0])
    slope_m = float(np.polyfit(np.log(H.EULER_STEPS), np.log(mid), 1)[0])
    return {"dt_s": list(H.EULER_STEPS), "euler_error_m": eul, "midpoint_error_m": mid,
            "euler_slope": slope_e, "midpoint_slope": slope_m,
            "euler_error_at_pora_dt_m": eul[list(H.EULER_STEPS).index(H.PORA_DT)]}


def field_study(m, H, out, suffix) -> dict:
    def U(q):
        return m.potential(q, H.PF_GOAL, H.CUP, H.K_ATT, H.K_REP, H.D0)

    runs, drawn = {}, {}
    for name, start, color in (("pass", H.PF_START_PASS, "tab:green"), ("trap", H.PF_START_TRAP, "tab:red")):
        path, reached = m.follow_field(start, H.PF_GOAL, H.CUP, H.MAX_STEP, H.GAIN, H.MAX_STEPS, H.TOL,
                                       H.K_ATT, H.K_REP, H.D0)
        end = path[-1]
        runs[name] = {"start": list(start), "reached": reached, "steps": len(path) - 1,
                      "path_length_m": float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))),
                      "end": [round(float(c), 4) for c in end],
                      "end_distance_to_goal_m": float(np.linalg.norm(end - np.array(H.PF_GOAL))),
                      "force_at_end": float(np.linalg.norm(m.force(end, H.PF_GOAL, H.CUP, H.K_ATT, H.K_REP, H.D0))),
                      "end_is_local_minimum": H.ring_is_higher(U, end),
                      "min_clearance_m": H.clearance(path, H.CUP)}
        drawn[f"start {tuple(start)}: {'reaches the goal' if reached else 'stuck'}"] = (path, color)

    grid = [(x, y) for x in np.arange(0.5, 9.51, 0.5) for y in np.arange(0.5, 9.51, 0.5)
            if H.clearance(np.array([x, y]), H.CUP) > 0.2 and math.hypot(x - H.PF_GOAL[0], y - H.PF_GOAL[1]) > 0.5]
    reached = [m.follow_field(s, H.PF_GOAL, H.CUP, H.MAX_STEP, H.GAIN, H.MAX_STEPS, H.TOL,
                              H.K_ATT, H.K_REP, H.D0)[1] for s in grid]
    runs["grid_of_starts"] = {"starts": len(grid), "reached": int(sum(reached)),
                              "trapped": int(len(grid) - sum(reached)), "spacing_m": 0.5}
    H.plot_field(U, drawn, out / f"sheet02_potential_field{suffix}.png", grid, reached)
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    args = parser.parse_args()
    m = course.load(HERE, args.target)
    H = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE)
    suffix = "" if course.target_name(args.target) == "solution" else "_exercise"

    results = {"target": course.target_name(args.target), "l_m": H.L_SHEET, "v_max_mps": H.V_MAX}
    results["ex1"] = ex1(m, H, out, suffix)
    results["ex2a_near_straight"] = near_straight(m, H)
    results["ex2"] = ex2(m, H, out, suffix)
    results["extension_euler"] = euler_study(m, H, out, suffix)
    results["extension_potential_field"] = field_study(m, H, out, suffix)
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")

    e1, e2, eu, pf = results["ex1"], results["ex2"], results["extension_euler"], results["extension_potential_field"]
    print(f"Ex 1: two half circles {e1['sweep_min_length_m']:.6f} m (pi/4 = {math.pi / 4:.6f}) for u in "
          f"{e1['sweep_u_range_with_min_length']}; turn-drive-turn {e1['plans']['turn_drive_turn']['length_m']:.6f} m")
    print(f"Ex 2: poses {e2['poses'][1:]}; max difference to the official solution "
          f"{e2['max_position_difference_m']:.1e} m")
    print(f"Euler: errors {[f'{e:.2e}' for e in eu['euler_error_m']]} m, slope {eu['euler_slope']:.3f}; "
          f"midpoint slope {eu['midpoint_slope']:.3f}")
    trap = pf["trap"]
    print(f"Field: pass {pf['pass']['reached']} in {pf['pass']['steps']} steps; trap stuck at {trap['end']}, "
          f"{trap['end_distance_to_goal_m']:.3f} m from the goal, local minimum {trap['end_is_local_minimum']}; "
          f"grid {pf['grid_of_starts']['reached']}/{pf['grid_of_starts']['starts']} reach the goal")
    print(f"Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
