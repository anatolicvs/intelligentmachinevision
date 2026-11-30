"""Lesson 11: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python physical_ai/lesson11_so101_task/run.py                     # our solution
  pixi run --frozen -e pora python physical_ai/lesson11_so101_task/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pora python physical_ai/lesson11_so101_task/run.py --quick             # the same, faster

Parts:
  1. Ex 1: the Menagerie SO-101 under zero action for 1 s (dt 1/120 s, decimation 4), relative and absolute
     targets, against the closed forms of drift speed and sag.
  2. Ex 2: the observation layouts of the vial task; a scripted policy with the training layout and with two
     swapped blocks; the privileged terms.
  3. Ex 3: Fisher's p and Wilson intervals of the course counts; the jaw flags after the arm sinks to the floor.
  4. Extension: vial masses drawn at startup and at each reset.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402


def action_part(m, h) -> tuple[dict, dict]:
    model = h.load_model()
    tab = h.actuator_table(model)
    runs = {"relative": h.rollout(model, m.joint_targets, seconds=1.0, relative=True),
            "absolute": h.rollout(model, m.joint_targets, seconds=1.0, relative=False)}
    rel = runs["relative"]
    i = int(np.argmin(np.abs(rel["t"] - 0.5)))
    bias_mid = h.gravity_bias(model, rel["q"][i])
    measured = h.measured_speed(rel, 0.5)
    closed = m.drift_speed(bias_mid, tab["kv"], tab["damping"], tab["frictionloss"])
    bias0 = h.gravity_bias(model, np.zeros(6))
    offset = runs["absolute"]["q"][-1] - runs["absolute"]["q"][0]
    # the closed-form trajectory of shoulder_lift: integrate the closed-form speed along the measured poses
    pred = np.zeros(len(rel["t"]))
    for k in range(1, len(rel["t"])):
        b = h.gravity_bias(model, rel["q"][k - 1])
        v = m.drift_speed(b, tab["kv"], tab["damping"], tab["frictionloss"])[1]
        pred[k] = pred[k - 1] + v * (rel["t"][k] - rel["t"][k - 1])
    out = {"joints": list(h.JOINTS), "physics_dt_s": h.PHYSICS_DT, "decimation": h.DECIMATION,
           "actuators": {k: v.tolist() for k, v in tab.items()},
           "relative": {"bias_at_0_5_s": bias_mid.tolist(), "speed_measured": measured.tolist(),
                        "speed_closed_form": closed.tolist(),
                        "moving": (np.abs(bias_mid) > tab["frictionloss"]).tolist(),
                        "drift_after_1_s_deg": np.degrees(rel["q"][-1] - rel["q"][0]).tolist()},
           "absolute": {"bias_at_start": bias0.tolist(), "offset_after_1_s_rad": offset.tolist(),
                        "sag_closed_form_rad": m.sag(bias0, tab["kp"]).tolist()}}
    plots = {"runs": runs, "prediction": {"relative": rel["q"][0, 1] + pred, "sag": m.sag(bias0, tab["kp"])}}
    return out, plots


def observation_part(m, h) -> tuple[dict, dict]:
    sizes = {name: max(stop for _, stop in m.layout(terms).values())
             for name, terms in (("arm04_policy", h.ARM04_POLICY), ("arm05_policy", h.ARM05_POLICY),
                                 ("arm05_critic", h.ARM05_CRITIC), ("arm06_proprio", h.ARM06_PROPRIO))}
    model = h.load_model()
    goal = np.array([0.4, -0.6, 0.5, 0.8, 0.3, 0.2])
    train = m.layout(h.ARM04_POLICY)
    swapped = m.layout([("joint_vel", 6), ("joint_pos", 6), ("previous_action", 6)])
    runs = {}
    final = {}
    for name, lay in (("same layout", train), ("swapped blocks", swapped)):
        policy = h.deploy(m, h.reach_policy(m.slice_back, train, goal), lay)
        runs[name] = h.rollout(model, m.joint_targets, policy=policy, seconds=3.0)
        final[name] = float(np.degrees(np.abs(runs[name]["q"][-1, :5] - goal[:5]).max()))
    teacher = m.layout(h.ARM05_POLICY)
    priv = m.privileged(teacher, h.DEPLOYABLE)
    out = {"sizes": sizes, "image_shape": list(h.ARM06_IMAGE), "goal_rad": goal.tolist(),
           "swap": {"final_error_deg": {"same": final["same layout"], "swapped": final["swapped blocks"]},
                    "vector_length": sizes["arm04_policy"]},
           "privileged": {"teacher": priv, "teacher_values": int(sum(teacher[n][1] - teacher[n][0] for n in priv)),
                          "critic": m.privileged(m.layout(h.ARM05_CRITIC), h.DEPLOYABLE),
                          "student": m.privileged(m.layout(h.ARM06_PROPRIO), h.DEPLOYABLE)}}
    return out, {"runs": runs, "goal": goal}


def count_part(m, h) -> dict:
    bs = h.benchmark_stats()
    rows = {}
    for name, (s, n) in h.EVALUATIONS.items():
        lo, hi = bs.wilson_interval(s, n)
        rows[name] = {"successes": s, "episodes": n, "rate": s / n, "low": lo, "high": hi, "remainder_mod_8": s % 8}
    for s in (5, 7):
        lo, hi = bs.wilson_interval(s, 10)
        rows[f"sim_{s}_of_10"] = {"successes": s, "episodes": 10, "rate": s / 10, "low": lo, "high": hi}
    floor = h.floor_touch_run(m.joint_targets)
    f = floor["forces"]
    flags = m.jaw_flags(f["fixed_unfiltered"], f["moving_filtered"], h.CONTACT_THRESHOLD)
    return {"intervals": rows, "fisher_teacher_student": m.fisher_p(1020, 1024, 1014, 1024),
            "fisher_7_vs_5_of_10": m.fisher_p(7, 10, 5, 10), "trials_needed_50_vs_70": bs.trials_needed(0.5, 0.7),
            "floor": {"fixed_unfiltered_N": f["fixed_unfiltered"], "moving_filtered_N": f["moving_filtered"],
                      "fixed_jaw_touches": floor["fixed_jaw_touches"], "gripper_height_m": floor["gripper_z"],
                      "flags": {k: bool(v) for k, v in flags.items()}}}


def draw_part(m, h) -> tuple[dict, dict]:
    lo, hi = h.VIAL_MASS_TRAINING
    draws = {mode: m.draw_physics(np.random.default_rng(11), 4096, 10, lo, hi, mode) for mode in ("startup", "reset")}
    out = {"range_kg": [lo, hi], "envs": 4096, "episodes": 10,
           "distinct_per_env": {k: int(np.median([len(np.unique(d[:, j])) for j in range(64)])) for k, d in draws.items()},
           "min_kg": {k: float(d.min()) for k, d in draws.items()}, "max_kg": {k: float(d.max()) for k, d in draws.items()}}
    return out, draws


def main() -> None:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)

    action, action_plot = action_part(m, h)
    observation, obs_plot = observation_part(m, h)
    counts = count_part(m, h)
    draws, draw_plot = draw_part(m, h)
    results = {"zero_action": action, "observation": observation, "counts": counts, "draws": draws}
    sources = {
        "zero_action": "helpers.rollout of the Menagerie SO-101, dt 1/120 s, decimation 4, joint_targets() before "
                       "each physics step; tests test_ex1_zero_action_*",
        "zero_action.relative.speed_closed_form": "drift_speed() with MuJoCo's bias force at 0.5 s",
        "zero_action.absolute.sag_closed_form_rad": "sag() with MuJoCo's bias force at the start",
        "observation.sizes": "layout() of the terms of LAB train-a-robot-arm/04, /05, /06; test "
                             "test_ex2_the_layouts_of_the_course_have_their_sizes",
        "observation.swap": "a scripted relative-action policy (gain 0.05) for 3 s; test "
                            "test_ex2_a_swap_of_two_blocks_keeps_the_shape_and_breaks_the_policy",
        "observation.privileged": "privileged() with helpers.DEPLOYABLE; test test_ex2_the_student_gets_no_"
                                  "privileged_term",
        "counts.intervals": "Wilson intervals of vla/vla_lab/benchmark_stats.py; test "
                            "test_ex3_teacher_and_student_are_not_distinguishable",
        "counts.fisher_teacher_student": "fisher_p(); test test_ex3_fisher_p_equals_scipy",
        "counts.trials_needed_50_vs_70": "benchmark_stats.trials_needed; test test_ex3_ten_episodes_cannot_"
                                         "separate_50_from_70_percent",
        "counts.floor": "6 s of zero action with relative targets above a floor; test "
                        "test_ex3_the_fixed_jaw_flag_fires_on_the_floor",
        "draws": "draw_physics() for 4096 environments and 10 episodes, seed 11; tests test_ext_*",
    }
    import mujoco
    import scipy
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions={"mujoco": mujoco.__version__, "numpy": np.__version__,
                                          "scipy": scipy.__version__})
    h.plot_zero_action(action_plot["runs"], 1, out / "lesson11_zero_action.png", action_plot["prediction"])
    h.plot_swap(obs_plot["runs"], obs_plot["goal"], out / "lesson11_swap.png")
    rows = [dict(v, label=f"{k}: {v['successes']} of {v['episodes']}") for k, v in counts["intervals"].items()]
    h.plot_intervals(rows, out / "lesson11_intervals.png")
    h.plot_draws(draw_plot, out / "lesson11_draws.png")

    print(f"wrote {path.relative_to(course.REPO)} and 4 figures in {out.relative_to(course.REPO)}/")
    print(f"  drift speed measured {np.round(action['relative']['speed_measured'], 4)}")
    print(f"  drift speed closed   {np.round(action['relative']['speed_closed_form'], 4)}")
    print(f"  sag measured {np.round(action['absolute']['offset_after_1_s_rad'], 7)}")
    print(f"  sag closed   {np.round(action['absolute']['sag_closed_form_rad'], 7)}")
    print(f"  layouts {observation['sizes']}, swap {observation['swap']['final_error_deg']}")
    print(f"  Fisher p {counts['fisher_teacher_student']:.4f}, 7 vs 5 of 10 {counts['fisher_7_vs_5_of_10']:.4f}")
    print(f"  floor {counts['floor']}")


if __name__ == "__main__":
    main()
