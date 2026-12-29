"""Lesson 04: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e newton python physical_ai/lesson04_drop_test/run.py                     # our solution
  pixi run --frozen -e newton python physical_ai/lesson04_drop_test/run.py --target exercise   # your exercise.py
  pixi run --frozen -e newton python physical_ai/lesson04_drop_test/run.py --quick             # shorter runs
  pixi run --frozen -e newton python physical_ai/lesson04_drop_test/run.py --gpu               # the GPU part

Parts:
  1. Ex 1: each broken stage of helpers.CASES: the cause from the schemas, the symptom in a Newton run.
  2. Ex 2: the fall before contact (8 and 16 substeps), the impact step, the rest height, the ground force.
  3. Ex 3: gravity in stage units: metre, centimetre and unauthored stages, and the centimetre stage after to_si.
  4. Extension: the accelerometer reading of the Newton and the MuJoCo drop; the GIF.
  --gpu: the loop of the Newton course with a CUDA graph (capture after or in the first frame) and the time of
         121 frames with and without the graph. Output: figures/results_gpu.json.
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402


def symptoms_part(m, h, seconds: float) -> tuple[dict, dict]:
    rows, traces = {}, {}
    for name, (kw, _) in h.CASES.items():
        stage = h.drop_stage(**kw)
        cause = m.diagnose(m.stage_report(stage))
        run = h.newton_drop(stage, seconds)
        unit = kw.get("mpu", 1.0) or 1.0                          # Newton reads an unauthored stage as metres
        row = {"cause": cause, "bodies": run["bodies"], "warnings": len(run["warnings"])}
        if run["bodies"]:
            row.update(z_start_m=round(run["z_start"] * unit, 6), z_end_m=round(float(run["z"][-1]) * unit, 6),
                       moved_m=round((run["z_start"] - float(run["z"][-1])) * unit, 6))
        rows[name] = row
        traces[name] = {"t": run["t"], "z_m": run["z"] * unit, "cause": cause}
    return rows, traces


def fall_part(m, h, quick: bool) -> tuple[dict, dict]:
    t_bias = 0.3
    free = {n: h.newton_drop(h.drop_stage(ground=False), 0.35, substeps=n) for n in (8, 16)}
    plot, bias = {}, {}
    for n, key in ((8, "dt"), (16, "dt_half")):
        run = free[n]
        k = int(round(t_bias / run["dt"])) - 1
        bias[key] = {"dt_s": run["dt"], "newton_m": float((h.Z0 - h.G * t_bias ** 2 / 2) - run["z"][k]),
                     "closed_m": m.free_fall_bias(h.G, run["dt"], t_bias),
                     "max_gap_to_euler_m": float(np.max(np.abs(run["z"] - m.euler_heights(h.Z0, h.G, run["dt"],
                                                                                           len(run["z"])))))}
        parabola = h.Z0 - h.G * run["t"] ** 2 / 2
        plot[key] = {"t": run["t"], "dt": run["dt"], "bias_newton": parabola - run["z"],
                     "bias_closed": np.array([m.free_fall_bias(h.G, run["dt"], t) for t in run["t"]])}
    seconds = 1.0 if quick else 1.5
    run = h.newton_drop(h.drop_stage(), seconds, sensor=True)
    half = h.SIZE / 2
    first = int(np.argmax(run["z"] <= half + 1e-4)) + 1
    k = m.impact_step(h.Z0, half, h.G, run["dt"])
    last = slice(-int(0.25 / run["dt"]), None)
    mass = run["mass"][0]
    force = float(np.mean(run["force"][last, 2]))
    mj = h.mujoco_drop(seconds)
    out = {
        "t_s": t_bias, "dt": bias["dt"], "dt_half": bias["dt_half"],
        "bias_ratio": bias["dt"]["newton_m"] / bias["dt_half"]["newton_m"],
        "impact": {"closed_form_s": float(np.sqrt(2 * (h.Z0 - half) / h.G)), "impact_step": k,
                   "impact_step_s": k * run["dt"], "newton_first_contact_step": first},
        "rest": {"newton_height_m": float(np.mean(run["z"][last])), "newton_max_gap_m": float(np.max(np.abs(
                 run["z"][last] - half))), "mujoco_height_m": float(mj["z"][-1]), "mass_kg": mass,
                 "ground_force_N": force, "mg_N": mass * h.G, "force_rel_error": abs(force - mass * h.G) / (mass * h.G),
                 "peak_force_N": float(np.max(run["force"][:, 2]))},
    }
    plot["contact"] = {"t": run["t"], "force_z": run["force"][:, 2], "mg": mass * h.G,
                       "impact_time_s": out["impact"]["closed_form_s"]}
    return out, {"plot": plot, "run": run, "mujoco": mj}


def units_part(m, h) -> tuple[dict, dict]:
    seconds = 0.6
    stages = {
        "metre stage": (h.drop_stage(), 1.0),
        "cm stage, no scene": (h.drop_stage(mpu=0.01, scene=False), 0.01),
        "unauthored units": (h.drop_stage(mpu=None), 1.0),
        "cm stage after to_si": (m.to_si(h.drop_stage(mpu=0.01)), 1.0),
    }
    traces, rows = {}, {}
    for name, (stage, unit) in stages.items():
        run = h.newton_drop(stage, seconds)
        traces[name] = {"t": run["t"], "z_m": run["z"] * unit}
        rows[name] = {"gravity_newton": [round(v, 5) for v in run["gravity"]], "warnings": run["warnings"],
                      "fall_at_0_3s_m": round(h.fall_distance(run, 0.3) * unit, 7)}
    rows["unauthored units"]["impact_s"] = float(traces["unauthored units"]["t"][
        int(np.argmax(traces["unauthored units"]["z_m"] <= h.SIZE / 2 + 1e-3))])
    metre = traces["metre stage"]["z_m"]
    out = {
        "stages": rows,
        "fall_ratio_scene_vs_no_scene_cm": rows["metre stage"]["fall_at_0_3s_m"] / rows["cm stage, no scene"][
            "fall_at_0_3s_m"],
        "to_si_max_gap_m": float(np.max(np.abs(traces["cm stage after to_si"]["z_m"] - metre))),
        "resolved": {name: m.resolved_gravity(stage) for name, (stage, _) in stages.items()},
    }
    return out, {"traces": traces}


def accelerometer_part(m, h, fall_runs) -> dict:
    out = {}
    for name, run in (("newton", fall_runs["run"]), ("mujoco", fall_runs["mujoco"])):
        f = m.specific_force(m.central_accel(run["z"], run["dt"]), -h.G)
        fall = slice(5, int(0.3 / run["dt"]))
        rest = slice(-int(0.25 / run["dt"]), None)
        out[name] = {"free_fall_max_abs": float(np.max(np.abs(f[fall]))), "rest_mean": float(np.mean(f[rest]))}
    acc = fall_runs["mujoco"]["acc"][:, 2]
    dt = fall_runs["mujoco"]["dt"]
    out["mujoco_sensor"] = {"free_fall_max_abs": float(np.max(np.abs(acc[5:int(0.3 / dt)]))),
                            "rest_mean": float(np.mean(acc[-int(0.25 / dt):])),
                            "peak": float(np.max(acc))}
    return out


def gpu_part(h, m) -> dict:
    import warp as wp
    device = "cuda:0"
    frames = 10
    eager = h.graph_drop(8, frames, device, "eager")
    graph = h.graph_drop(8, frames, device, "graph")
    first = h.graph_drop(8, frames, device, "capture_first")
    closed = m.euler_heights(h.Z0, h.G, eager["dt"], 8 * frames)

    def substeps_done(z):
        """The Euler step count of the closed form for each frame height (0: the start height)."""
        heights = np.concatenate([[h.Z0], closed])
        return [int(np.argmin(np.abs(heights - v))) for v in z]

    timing = {}
    for mode in ("eager", "graph"):
        h.graph_drop(8, 3, device, mode)                  # warm-up: kernels loaded
        t0 = time.perf_counter()
        run = h.graph_drop(8, 121, device, mode)
        timing[mode + "_s"] = round(time.perf_counter() - t0, 3)
        timing[mode + "_frames"] = run["frames"]
    return {
        "device": wp.get_device(device).name,
        "capture_does_not_step": bool(first["z_after_capture"] == first["z_before_capture"]),
        "eager_8": {"substeps_done": substeps_done(eager["z"])},
        "graph_8": {"substeps_done": substeps_done(graph["z"]),
                    "max_gap_to_eager_m": float(np.max(np.abs(graph["z"] - eager["z"])))},
        "capture_first_8": {"substeps_done": substeps_done(first["z"])},
        "timing_121_frames": timing,
    }


def main() -> None:
    args = course.run_parser(__doc__, gpu=True).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)
    versions = course.versions("newton", "warp-lang", "usd-core", "mujoco", "numpy")

    if args.gpu:
        results = {"graph": gpu_part(h, m)}
        sources = {"graph": "helpers.graph_drop on cuda:0, 8 substeps: eager, the loop of NEW core-concepts (capture "
                            "after an eager frame) and the loop of NEW robot-control (capture in frame 0); "
                            "substeps_done: the Euler step count of each frame height; tests test_gpu_*; timing: "
                            "wall clock of one graph_drop call of 121 frames (model build included) after a "
                            "warm-up call"}
        path = course.write_results(HERE, results, sources, target=target, quick=args.quick, gpu=True,
                                    device="cuda:0", versions=versions)
        g = results["graph"]
        print(f"wrote {path.relative_to(course.REPO)} on {g['device']}")
        print(f"  capture steps: {not g['capture_does_not_step']}; graph gap {g['graph_8']['max_gap_to_eager_m']}")
        for key in ("eager_8", "graph_8", "capture_first_8"):
            print(f"  {key}: {g[key]['substeps_done']}")
        print(f"  timing: {g['timing_121_frames']}")
        return

    t0 = time.perf_counter()
    seconds = 0.6
    symptoms, traces = symptoms_part(m, h, seconds)
    fall, fall_runs = fall_part(m, h, args.quick)
    units, units_plot = units_part(m, h)
    accel = accelerometer_part(m, h, fall_runs)
    results = {"symptoms": symptoms, "fall": fall, "units": units, "accelerometer": accel,
               "run_seconds": round(time.perf_counter() - t0, 1)}
    sources = {
        "symptoms": "diagnose(stage_report(stage)) for each stage of helpers.CASES; Newton 1.8 XPBD on the CPU, "
                    "0.6 s; tests test_ex1_each_broken_stage_has_its_cause and "
                    "test_ex1_the_cause_predicts_what_newton_does",
        "fall.dt": "Newton free fall (no ground), 8 substeps of a 60 Hz frame; bias at t = 0.3 s; tests "
                   "test_ex2_newton_falls_like_the_euler_closed_form and test_ex2_halving_the_step_halves_the_bias",
        "fall.dt_half": "the same with 16 substeps",
        "fall.impact": "impact_step against the first Newton step at or below 0.25 m + 1e-4 m; closed form "
                       "sqrt(2 * 0.75 / 9.81); test test_ex2_impact_step_is_newtons_first_contact",
        "fall.rest": "Newton SensorContact on the cube, mean of the last 0.25 s; MuJoCo 3.17 drop of the same "
                     "cube; tests test_ex2_rest_height_and_ground_force and test_ex2_mujoco_gives_the_same_rest",
        "units": "Newton runs of four stages, 0.6 s; resolved_gravity; tests test_ex3_*",
        "accelerometer": "specific_force(central_accel(z)) of the Newton and the MuJoCo trace; the MuJoCo "
                         "accelerometer sensor; test test_ext_accelerometer_reads_zero_in_free_fall_and_g_at_rest",
        "run_seconds": "wall time of this run.py",
    }
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions=versions)
    h.plot_symptoms(traces, out / "lesson04_symptoms.png")
    h.plot_fall(fall_runs["plot"], out / "lesson04_fall.png")
    h.plot_units(units_plot, out / "lesson04_units.png")
    h.drop_gif(fall_runs["run"], fall_runs["mujoco"], out / "lesson04_drop.gif", frames=30 if args.quick else 45)

    print(f"wrote {path.relative_to(course.REPO)} and 4 figures in {out.relative_to(course.REPO)}/")
    for name, row in symptoms.items():
        print(f"  {name:20} {row}")
    print(f"  bias at 0.3 s: {fall['dt']['newton_m']:.4e} m (closed {fall['dt']['closed_m']:.4e}); half dt "
          f"{fall['dt_half']['newton_m']:.4e} m; ratio {fall['bias_ratio']:.4f}")
    print(f"  impact: {fall['impact']}")
    print(f"  rest: {fall['rest']}")
    print(f"  units: ratio {units['fall_ratio_scene_vs_no_scene_cm']:.4f}, to_si gap {units['to_si_max_gap_m']:.2e}")
    for name, row in units["stages"].items():
        print(f"    {name:22} {row}")
    print(f"  accelerometer: {accel}")
    print(f"  run.py: {results['run_seconds']} s")


if __name__ == "__main__":
    main()
