"""Lesson 14: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root; the lesson runs in the pixi environment "pora"):
  pixi run --frozen -e pora python physical_ai/check.py fetch --lesson 14                        # once, with internet
  pixi run --frozen -e pora python physical_ai/lesson14_actuation_gap/run.py                     # our solution
  pixi run --frozen -e pora python physical_ai/lesson14_actuation_gap/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pora python physical_ai/lesson14_actuation_gap/run.py --quick             # 8 held-out motions

Parts:
  1. The logs: 50 real motions of SAGE; command spacing; the sign of the logged torque.
  2. Ex 1: the replay check against the exact ODE; the Menagerie SO-101 replays each motion; lag, sag and RMSE.
  3. Ex 2: the first-order actuator model of each joint, fitted on four excitation motions.
  4. Ex 3: the dead time and the play of each joint; the gap ledger on the held-out motions.
  5. Extension: the calibration statistics of the workshop.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402

GAINS = [(100.0, 2.0, 0.05), (998.22, 2.731, 0.028), (20.0, 0.5, 0.03), (250.0, 25.0, 0.11), (5.0, 0.3, 0.04)]


def deg(x) -> list[float]:
    return [round(float(v), 3) for v in np.degrees(np.atleast_1d(x))]


def main() -> int:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    mod = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    from physical_ai.common import plots
    out = course.figures_dir(HERE, quick=args.quick, target=target)
    res: dict = {}
    t_start = time.time()

    # ---------------------------------------------------------------- the replay check (no data needed)
    t = np.arange(50) * h.DT
    errors, coarse = [], []
    for kp, kv, inertia in GAINS:
        q = mod.replay(h.one_joint_model(kp, kv, inertia), np.full((50, 1), 0.5), np.zeros(1), substeps=40)[:, 0]
        exact = h.step_ode(kp, kv, inertia, 0.5, t)
        errors.append(float(np.abs(q - exact).max()))
        q5 = mod.replay(h.one_joint_model(kp, kv, inertia, 0.005, "implicitfast"), np.full((50, 1), 0.5),
                        np.zeros(1), substeps=4)[:, 0]
        coarse.append(float(np.abs(q5 - exact).max()))
    res["replay_check"] = {"gains": [list(g) for g in GAINS], "max_error_rad_rk4_0p5ms": errors,
                           "max_error_rad_implicitfast_5ms": coarse}

    names = h.motions()
    if not names:
        res["data"] = "missing: run check.py fetch --lesson 14"
        course.write_results(HERE, res, {"replay_check": "test test_ex1_replay_matches_the_exact_servo_step"},
                             target=target, quick=args.quick, versions=course.versions("mujoco", "numpy", "scipy"))
        print("no SAGE logs: wrote the replay check only")
        return 0
    logs = {m: h.load_sage(m) for m in names}
    manifest = json.loads((course.data_dir(14) / "sage" / "MANIFEST.json").read_text())
    real_files = [p for p in manifest["files"] if p.startswith("output/real/so101/custom/")]

    # ---------------------------------------------------------------- the logs
    step = logs["step_response"]
    spacing = np.diff(step["t_us"])
    all_spacing = np.concatenate([np.diff(lg["t_us"]) for lg in logs.values()])
    res["logs"] = {
        "motions": len(names), "files": len(real_files),
        "megabytes": round(sum(manifest["files"][p]["bytes"] for p in real_files) / 1e6, 2),
        "commit": manifest["commit"][:7], "joints": step["sage_names"],
        "minutes": round(sum(lg["t"][-1] for lg in logs.values()) / 60.0, 1),
        "spacing_us_step_response": {"min": round(float(spacing.min())), "median": round(float(np.median(spacing))),
                                     "max": round(float(spacing.max()))},
        "spacing_us_all": {"median": round(float(np.median(all_spacing))), "max": round(float(all_spacing.max()))},
        "state_stamp_equals_command_stamp": all(np.array_equal(lg["t_us"], lg["t_state_us"]) for lg in logs.values()),
    }
    tau = np.concatenate([lg["tau"].ravel() for lg in logs.values()])
    qd = np.concatenate([lg["qd"].ravel() for lg in logs.values()])
    res["torque_sign"] = {"values": int(tau.size), "negative": int((tau < 0).sum()), "zero": int((tau == 0).sum()),
                          "velocity_negative": int((qd < 0).sum()), "velocity_positive": int((qd > 0).sum())}

    # ---------------------------------------------------------------- Ex 1: replay and measure
    model = h.so101_model()
    sims = {m: mod.replay(model, lg["q_cmd"][:, :5], lg["q"][0, :5]) for m, lg in logs.items()}
    step_gap = mod.gap_metrics(step["q"][:, :5], sims["step_response"])
    step_cmd = mod.gap_metrics(sims["step_response"], step["q_cmd"][:, :5])
    res["gap_step_response"] = {
        "joints": h.ARM, "rmse_deg": deg([g["rmse"] for g in step_gap]),
        "lag_ms": [g["lag"] * 20 for g in step_gap], "offset_deg": deg([g["offset"] for g in step_gap]),
        "rmse_aligned_deg": deg([g["rmse_aligned"] for g in step_gap]),
        "sim_to_command_rmse_deg": deg([g["rmse"] for g in step_cmd]),
    }
    all_gap = [mod.gap_metrics(logs[m]["q"][:, :5], sims[m]) for m in names]
    res["gap_all_motions"] = {
        "rmse_deg_mean": deg(np.mean([[g["rmse"] for g in row] for row in all_gap], axis=0)),
        "lag_ms_median": [int(v) for v in np.median([[g["lag"] * 20 for g in row] for row in all_gap], axis=0)],
    }
    j_elbow = h.ARM.index("elbow_flex")
    window = (step["t"] >= 10) & (step["t"] <= 30)
    h.plot_motion(step["t"][window], step["q"][window, j_elbow],
                  {"Menagerie SO-101 in MuJoCo (kp 998.22)": sims["step_response"][window, j_elbow],
                   "command": step["q_cmd"][window, j_elbow]},
                  out / "lesson14_replay.png", "Motion step_response: the real elbow comes later and stops short",
                  "elbow_flex")

    # ---------------------------------------------------------------- Ex 2 and Ex 3: fit and structure
    train = [logs[m] for m in h.TRAIN]
    held_names = h.held_out()[::6] if args.quick else h.held_out()
    params = []
    for j in range(5):
        delay, rmse, fit = mod.best_delay([(m["q_cmd"][:, j], m["q"][:, j]) for m in train], range(0, 9))
        pairs = [(mod.simulate_fopdt(m["q_cmd"][:, j], m["q"][0, j], fit["alpha"], fit["offset"], delay),
                  m["q"][:, j]) for m in train]
        width, wrmse = mod.fit_backlash(pairs, np.radians(np.arange(0.0, 3.01, 0.05)))
        hold = logs["static_holding"]
        weak = mod.fit_fopdt([(hold["q_cmd"][:, j], hold["q"][:, j])], delay)["cond"]
        params.append({"joint": h.ARM[j], "delay": delay, "alpha": fit["alpha"], "offset": fit["offset"],
                       "width": width, "cond_train": fit["cond"], "cond_static_holding": weak,
                       "train_rmse_deg": deg(rmse)[0], "train_rmse_with_play_deg": deg(wrmse)[0]})
    res["fit"] = [{"joint": p["joint"], "delay_ms": p["delay"] * 20, "alpha": round(p["alpha"], 4),
                   "time_constant_ms": round(-h.DT / math.log(1 - p["alpha"]) * 1000, 1),
                   "offset_deg": deg(p["offset"])[0], "play_deg": deg(p["width"])[0],
                   "cond_train": round(p["cond_train"], 1), "cond_static_holding": round(p["cond_static_holding"], 1),
                   "train_rmse_deg": p["train_rmse_deg"], "train_rmse_with_play_deg": p["train_rmse_with_play_deg"]}
                  for p in params]
    ledger = {"Menagerie servo": [], "fitted actuator model": [], "model + play": [], "MuJoCo + model + play": []}
    wins = {"fitted": [0] * 5, "play": [0] * 5}
    for m in held_names:
        lg = logs[m]
        rows = {k: [] for k in ledger}
        for j, p in enumerate(params):
            q = mod.simulate_fopdt(lg["q_cmd"][:, j], lg["q"][0, j], p["alpha"], p["offset"], p["delay"])
            qp = mod.backlash(q, p["width"], lg["q"][0, j])
            real = lg["q"][:, j]
            rows["Menagerie servo"].append(np.sqrt(np.mean((sims[m][:, j] - real) ** 2)))
            rows["fitted actuator model"].append(np.sqrt(np.mean((q - real) ** 2)))
            rows["model + play"].append(np.sqrt(np.mean((qp - real) ** 2)))
        full = h.fopdt_target_replay(mod, model, lg, params)
        rows["MuJoCo + model + play"] = list(np.sqrt(np.mean((full - lg["q"][:, :5]) ** 2, axis=0)))
        for k in ledger:
            ledger[k].append(rows[k])
        for j in range(5):
            wins["fitted"][j] += int(rows["fitted actuator model"][j] < rows["Menagerie servo"][j])
            wins["play"][j] += int(rows["model + play"][j] < rows["fitted actuator model"][j])
    res["ledger"] = {"held_out_motions": len(held_names), "joints": h.ARM,
                     **{k: deg(np.mean(v, axis=0)) for k, v in ledger.items()},
                     "motions_where_the_fit_beats_menagerie": wins["fitted"],
                     "motions_where_play_helps": wins["play"]}
    h.plot_ledger({k: np.degrees(np.mean(v, axis=0)) for k, v in ledger.items()}, out / "lesson14_ledger.png",
                  f"Mean RMSE on {len(held_names)} held-out motions, stage by stage")
    demo = logs["pick_place"]
    p = params[j_elbow]
    q_fit = mod.simulate_fopdt(demo["q_cmd"][:, j_elbow], demo["q"][0, j_elbow], p["alpha"], p["offset"], p["delay"])
    window = (demo["t"] >= 20) & (demo["t"] <= 45)
    h.plot_motion(demo["t"][window], demo["q"][window, j_elbow],
                  {"Menagerie servo": sims["pick_place"][window, j_elbow],
                   "fitted actuator model": q_fit[window],
                   "model + play": mod.backlash(q_fit, p["width"], demo["q"][0, j_elbow])[window]},
                  out / "lesson14_fit.png", "Held-out motion pick_place, elbow_flex", "elbow_flex")
    back = logs["backlash_detection"]
    q_fit = mod.simulate_fopdt(back["q_cmd"][:, j_elbow], back["q"][0, j_elbow], p["alpha"], p["offset"], p["delay"])
    window = (back["t"] >= 5) & (back["t"] <= 10)
    q_play = mod.backlash(q_fit, p["width"], back["q"][0, j_elbow])
    res["backlash_window"] = {"motion": "backlash_detection", "joint": "elbow_flex", "seconds": [5, 10],
                              **{f"{name}_range_deg": round(float(np.degrees(np.ptp(v[window]))), 2)
                                 for name, v in (("command", back["q_cmd"][:, j_elbow]),
                                                 ("real", back["q"][:, j_elbow]), ("model", q_fit),
                                                 ("model_play", q_play))}}
    h.plot_motion(back["t"][window], back["q"][window, j_elbow],
                  {"command": back["q_cmd"][window, j_elbow], "fitted actuator model": q_fit[window],
                   f"model + play of {np.degrees(p['width']):.2f} deg":
                       mod.backlash(q_fit, p["width"], back["q"][0, j_elbow])[window]},
                  out / "lesson14_backlash.png", "Motion backlash_detection, elbow_flex: small reversals",
                  "elbow_flex")

    # ---------------------------------------------------------------- Extension: calibration
    stats = h.calibration_stats()
    cal = h.calibrations()
    joints = list(stats)
    example = {"shoulder_pan": 2718, "shoulder_lift": 2353, "elbow_flex": 2230, "wrist_flex": 2331,
               "wrist_roll": 3857, "gripper": 1483}
    table = {j: {"mean": m, "std": s} for j, m, s in zip(joints, [2725, 2350, 2222, 2329, 4026, 1475],
                                                          [32, 77, 9, 17, 114, 33])}
    ranges = {f: {j: c[j]["range_max"] - c[j]["range_min"] for j in joints} for f, c in cal.items()}
    kept = np.array([[r[j] for j in joints] for f, r in ranges.items() if f != "follower_arm_1"])
    everything = np.array([[r[j] for j in joints] for r in ranges.values()])
    res["calibration"] = {
        "files": len(cal), "stats_n": sorted({stats[j]["n"] for j in joints}),
        "z_scores_stats_file": {j: round(v, 2) for j, v in mod.z_scores(example, stats).items()},
        "z_scores_rounded_table": {j: round(v, 2) for j, v in mod.z_scores(example, table).items()},
        "wrap_margin_ticks_wrist_roll_mean": round(mod.wrap_margin(stats["wrist_roll"]["mean"]), 2),
        "wrap_margin_deg_wrist_roll_mean": round(mod.wrap_margin(stats["wrist_roll"]["mean"]) * 360 / 4096, 2),
        "left_out_file": "follower_arm_1",
        "follower_arm_1_ranges": ranges.get("follower_arm_1"),
        "std_without_it": dict(zip(joints, np.round(kept.std(0), 2).tolist())),
        "std_with_all_16": dict(zip(joints, np.round(everything.std(0), 2).tolist())),
        "wrist_roll_full_turn_files": sorted(f for f, r in ranges.items() if r["wrist_roll"] >= 4095),
    }
    fig, ax = plots.figure(7.2, 3.8)
    for i, (f, c) in enumerate(cal.items()):
        for k, j in enumerate(joints):
            span = mod.ticks_to_rad([c[j]["range_min"], c[j]["range_max"]], c[j]["range_min"], c[j]["range_max"])
            color = plots.COLORS["uncertainty"] if f == "follower_arm_1" else plots.COLORS["state"]
            ax.plot([k + (i - 7.5) * 0.04] * 2, np.degrees(span), lw=1.4, color=color, alpha=0.8)
    ax.axhline(180, color=plots.COLORS["model"], lw=0.8, ls="--")
    ax.axhline(-180, color=plots.COLORS["model"], lw=0.8, ls="--")
    ax.set_xticks(range(len(joints)), joints, fontsize=8)
    ax.set_ylabel("calibrated range about its middle (deg)")
    ax.grid(alpha=0.3, axis="y")
    ax.set_title("16 calibrations of the workshop (orange: follower_arm_1); dashed: one full turn", fontsize=9)
    plots.save(fig, out / "lesson14_calibration.png")
    res["run_seconds"] = round(time.time() - t_start, 1)

    sources = {
        "replay_check": "replay() of a one-joint MuJoCo servo against helpers.step_ode (SciPy solve_ivp); test test_ex1_replay_matches_the_exact_servo_step",
        "logs": "SAGE commit 5b31cfa, output/real/so101/custom (fetch.py, MANIFEST.json); test test_ex1_the_logs_hold_fifty_motions_at_fifty_hertz",
        "torque_sign": "all values of state_motor.csv of the 50 motions; test test_pitfall_the_logged_torque_has_no_sign",
        "gap_step_response": "replay() of the Menagerie SO-101 and gap_metrics(real, sim); test test_ex1_the_real_arm_lags_and_sags_against_the_menagerie_servo",
        "gap_all_motions": "gap_metrics(real, Menagerie replay) of each of the 50 motions",
        "fit": "best_delay(), fit_fopdt() and fit_backlash() on the motions of helpers.TRAIN; condition number of static_holding at the same delay",
        "ledger": "mean RMSE on the held-out motions (helpers.held_out); test test_ex3_each_stage_closes_part_of_the_gap_on_held_out_motions",
        "backlash_window": "peak-to-peak range over 5 s to 10 s of the elbow in backlash_detection (the figure lesson14_backlash.png)",
        "calibration": "workshop commit ce807d9: calibration_stats.json and sample_callibrations/; tests test_ext_z_scores_reproduce_the_check_of_s2r_07 and test_ext_the_statistics_leave_out_one_sample_file",
    }
    path = course.write_results(HERE, res, sources, target=target, quick=args.quick,
                                versions=course.versions("mujoco", "numpy", "scipy"))
    print(f"wrote {path.relative_to(course.REPO)} and the figures in {out.relative_to(course.REPO)} "
          f"({res['run_seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
