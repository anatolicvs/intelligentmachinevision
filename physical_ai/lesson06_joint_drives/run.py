"""Lesson 06: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e newton python physical_ai/lesson06_joint_drives/run.py                     # our solution
  pixi run --frozen -e newton python physical_ai/lesson06_joint_drives/run.py --target exercise   # your exercise.py
  pixi run --frozen -e newton python physical_ai/lesson06_joint_drives/run.py --quick             # no robot drive

Parts:
  1. Ex 1: the drive values of the course pages in USD units and as Newton's importer reads them.
  2. Ex 2: position steps of a SimpleRobot wheel for three damping ratios (Featherstone), one step in MuJoCo C and
     one in XPBD with the same gains.
  3. Ex 3: a velocity step with a torque limit (MuJoCo C) and without (Featherstone); the damping of the course in
     four solvers; the SimpleRobot on the ground with the drive of the course.
  4. Extension: the spectral radius of one explicit drive step; Natural Frequency 300 at 60 Hz in three solvers.
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402

DEG = math.pi / 180.0


def closed_step(t, wn, zeta, target):
    wd = wn * math.sqrt(1 - zeta * zeta)
    return target * (1 - np.exp(-zeta * wn * t) * (np.cos(wd * t) + zeta / math.sqrt(1 - zeta * zeta) * np.sin(wd * t)))


def units_part(m, h) -> tuple[dict, list]:
    cases = {
        "SIM building/01, rear wheel": ("Rear_Left_Joint", {"damping": 10000.0, "target_vel": 50.0}),
        "GFR twin/02, elbow (USD table)": ("Front_Left_Joint", {"stiffness": 0.698132, "damping": 0.174533,
                                                                "target_pos": 29.79, "max_force": 300.0}),
        "GFR twin/03, hip as printed": ("Front_Left_Joint", {"stiffness": 2.61, "damping": 0.087}),
    }
    out, rows = {}, []
    for name, (joint, values) in cases.items():
        stage = h.rig_stage(joint, **values)
        ours = m.drive_si(stage.GetPrimAtPath(f"/SimpleRobot/joints/{joint}"))
        newton = h.newton_drive(stage, joint)
        finite = lambda d: {k: (v if not isinstance(v, float) or math.isfinite(v) else None)  # noqa: E731
                            for k, v in d.items() if k != "kind"}           # JSON has no infinity: None = no limit
        out[name] = {"usd": values, "drive_si": finite(ours), "newton": finite(newton)}
        rows.append({"source": name, "USD values (per degree)": ", ".join(f"{k} {v:g}" for k, v in values.items()),
                     "Newton (per radian)": f"kp {newton['stiffness']:.6g}, kd {newton['damping']:.6g}, "
                                            f"q* {newton['target_pos']:.6g}, qd* {newton['target_vel']:.6g}"})
    out["isaac_lab_h1_hip_to_usd"] = m.usd_gains(150.0, 5.0, 0.0, 0.0)
    out["isaac_lab_elbow_to_usd"] = m.usd_gains(40.0, 10.0, 0.52, 100.0)
    return out, rows


def steps_part(m, h, inertia: float) -> tuple[dict, dict]:
    target = 30 * DEG
    out, plot = {}, {}
    for zeta in (0.1, 0.2, 0.5):
        kp, kd = m.pd_gains(inertia, 10.0, zeta)
        usd = m.usd_gains(kp, kd, target, 0.0)
        stage = h.rig_stage("Front_Left_Joint", stiffness=usd["stiffness"], damping=usd["damping"],
                            target_pos=usd["target_pos"])
        r = h.run_rig(stage, "Front_Left_Joint", "featherstone", 1.6, 2.5e-4)
        metrics = m.step_metrics(r["t"], r["q"], target)
        closed = closed_step(r["t"], 10.0, zeta, target)
        row = {"kp": kp, "kd": kd, "featherstone": metrics,
               "closed": {"overshoot": math.exp(-math.pi * zeta / math.sqrt(1 - zeta * zeta)),
                          "period": 2 * math.pi / (10.0 * math.sqrt(1 - zeta * zeta))},
               "featherstone_max_gap_deg": float(np.degrees(np.max(np.abs(r["q"] - closed))))}
        entry = {"t": r["t"], "q": r["q"], "closed": closed}
        if zeta == 0.2:
            for solver, dt in (("mujoco", 1e-3), ("xpbd", 1e-3)):
                s = h.run_rig(stage, "Front_Left_Joint", solver, 1.6, dt)
                row[solver] = m.step_metrics(s["t"], s["q"], target)
                if solver == "xpbd":
                    entry["xpbd_q"] = np.interp(r["t"], s["t"], s["q"])
        out[f"zeta_{str(zeta).replace('.', 'p')}"] = row
        plot[f"zeta {zeta}"] = entry
    return out, plot


def velocity_part(m, h, inertia: float, quick: bool) -> tuple[dict, dict]:
    kd, w, tau_max = 40.0 * inertia, 2.0, 10.0 * inertia
    stage = h.rig_stage("Rear_Left_Joint", damping=kd * DEG, target_vel=w / DEG, max_force=tau_max)
    runs, out = {}, {"kd": kd, "w_target": w, "max_force": tau_max, "inertia": inertia}
    for solver, limit in (("mujoco", tau_max), ("featherstone", math.inf)):
        r = h.run_rig(stage, "Rear_Left_Joint", solver, 0.4, 1e-4)
        r["closed"] = m.velocity_step(r["t"], inertia, kd, w, limit)
        runs[solver] = r
        out[solver] = {"max_gap_rad_s": float(np.max(np.abs(r["qd"] - r["closed"]))),
                       "rate_at_0_1s": float(r["qd"][int(0.1 / 1e-4) - 1]), "closed_at_0_1s": float(r["closed"][
                           int(0.1 / 1e-4) - 1])}
    out["knee_s"] = (w - tau_max / kd) * inertia / tau_max
    hstep = 1.0 / 480.0
    course_kd = 10000.0 / DEG
    course = h.rig_stage("Rear_Left_Joint", damping=10000.0, target_vel=50.0)
    c = {"w_target": 50 * DEG, "factor": m.explicit_damper_factor(inertia, course_kd, hstep)}
    for solver in ("featherstone", "mujoco_euler", "mujoco", "xpbd"):
        r = h.run_rig(course, "Rear_Left_Joint", solver, 6 * hstep, hstep)
        c[solver] = {"qd": [float(v) for v in r["qd"]]}
    out["course_damping"] = c
    if not quick:
        robot = h.drive_robot(3.0)
        last = slice(-int(1.0 / robot["dt"]), None)
        out["robot"] = {"wheel_rate_rad_s": float(np.mean(robot["wheel_rate"][last])),
                        "speed_m_s": float(np.mean(robot["speed"][last])),
                        "omega_r_m_s": 50 * DEG * robot["wheel_radius"], "distance_3s_m": float(robot["x"][-1] -
                                                                                               robot["x"][0])}
    return out, {"runs": runs, "w_target": w, "course": c}


def stability_part(m, h, inertia: float) -> tuple[dict, dict]:
    hstep = 1.0 / 60.0
    x = np.linspace(0.01, 6.0, 300)
    radius = {z: [m.explicit_pd_radius(xi / hstep, z, hstep) for xi in x] for z in (0.0, 0.2, 0.7, 1.0)}
    nf = {"wn_h": 300.0 * hstep, "explicit_radius": {f"zeta_{str(z).replace('.', 'p')}": m.explicit_pd_radius(
        300.0, z, hstep) for z in (0.005, 0.2, 0.7, 1.0)}}
    for zeta in (0.7, 2.0):
        kp, kd = m.pd_gains(inertia, 300.0, zeta)
        stage = h.rig_stage("Front_Left_Joint", stiffness=kp * DEG, damping=kd * DEG, target_pos=10.0)
        for solver in ("featherstone", "mujoco", "xpbd"):
            r = h.run_rig(stage, "Front_Left_Joint", solver, 1.0, hstep)
            nf[f"{solver}_zeta_{str(zeta).replace('.', 'p')}"] = {"q_end_rad": float(r["q"][-1]), "max_abs_rad": float(np.max(np.abs(r["q"])))}
    nf["target_rad"] = 10 * DEG
    points = {"NF 300 at 60 Hz, zeta 0.7": (300.0 * hstep, nf["explicit_radius"]["zeta_0p7"])}
    return nf, {"x": x, "radius": {str(k): v for k, v in radius.items()}, "points": points}


def main() -> None:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)
    t0 = time.perf_counter()
    inertia = h.wheel_inertia()
    units, unit_rows = units_part(m, h)
    steps, step_plot = steps_part(m, h, inertia)
    velocity, vel_plot = velocity_part(m, h, inertia, args.quick)
    stability, stab_plot = stability_part(m, h, inertia)
    results = {"wheel_inertia_kg_m2": inertia, "units": units, "steps": steps, "velocity": velocity,
               "stability": stability, "run_seconds": round(time.perf_counter() - t0, 1)}
    sources = {
        "wheel_inertia_kg_m2": "m r^2 / 2 of the SimpleRobot wheel of lesson 05 (density 1000 kg/m^3, r 0.375 m, "
                               "width 0.25 m)",
        "units": "drive_si on USD drives with the values of SIM building/01 and GFR twin/02 and twin/03; Newton's USD "
                 "importer; tests test_ex1_*",
        "steps": "a step of 30 degrees on the front left wheel, wn 10 rad/s; Featherstone dt 2.5e-4 s, MuJoCo C and "
                 "XPBD dt 1e-3 s; step_metrics; tests test_ex2_*",
        "velocity": "a velocity step of 2 rad/s on the rear left wheel, dt 1e-4 s; the course damping at dt 1/480 s; "
                    "tests test_ex3_*",
        "stability": "explicit_pd_radius over wn h; the front left wheel with wn 300 rad/s at dt 1/60 s in three "
                     "solvers; tests test_ext_*",
        "run_seconds": "wall time of this run.py",
    }
    versions = course.versions("newton", "warp-lang", "usd-core", "mujoco", "numpy")
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions=versions)
    h.plot_units(unit_rows, out / "lesson06_units.png")
    h.plot_steps(step_plot, out / "lesson06_steps.png")
    h.plot_velocity(vel_plot, out / "lesson06_velocity.png")
    h.plot_stability(stab_plot, out / "lesson06_stability.png")
    print(f"wrote {path.relative_to(course.REPO)} and 4 figures in {out.relative_to(course.REPO)}/")
    print(f"  wheel inertia {inertia}")
    for k, v in units.items():
        print(f"  units {k}: {v}")
    for k, v in steps.items():
        print(f"  steps {k}: {v}")
    for k, v in velocity.items():
        print(f"  velocity {k}: {v}")
    print(f"  stability: {stability}")
    print(f"  run.py: {results['run_seconds']} s")


if __name__ == "__main__":
    main()
