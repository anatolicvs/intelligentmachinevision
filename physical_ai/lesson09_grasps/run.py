"""Lesson 09: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python physical_ai/lesson09_grasps/run.py                     # our solution
  pixi run --frozen -e pora python physical_ai/lesson09_grasps/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pora python physical_ai/lesson09_grasps/run.py --quick             # 40 box poses

Parts:
  1. Ex 1: the grasp set of the box (our JSON schema) and the composed frames against MuJoCo sites.
  2. Ex 2: the approach gap of frames that the arm takes; the inverse kinematics on reachable frames; the share of
     random box poses that the sets of 1, 3 and 5 grasps can pick; the DLS step against Isaac Lab (if available).
  3. Ex 3: hold trials of the box in MuJoCo for several masses, mu 0.3 and 0.6, gravity on and off; the heaviest
     held box by bisection against the friction limit; a GIF of a held and a slipping box.
  4. Extension: a free box moved by a critically damped drag force, and a box teleported into a wall.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402


def transform_part(m, h) -> dict:
    import mujoco
    grasps = h.grasp_set()
    frames = [h.grasp_matrix(g) for g in grasps]
    t_wb = h.base_pose()
    worst = 0.0
    for t_wo in h.box_poses(5, seed=3):
        q_obj = h.matrix_to_quat_wxyz(t_wo[:3, :3])
        sites = "".join(f'<site name="s{i}" pos="{" ".join(map(repr, map(float, f[:3, 3])))}" '
                        f'quat="{" ".join(map(repr, map(float, h.matrix_to_quat_wxyz(f[:3, :3]))))}"/>'
                        for i, f in enumerate(frames))
        xml = (f'<mujoco><worldbody><body name="box" pos="{" ".join(map(repr, map(float, t_wo[:3, 3])))}" '
               f'quat="{" ".join(map(repr, map(float, q_obj)))}"><freejoint/>'
               f'<geom type="box" size="0.015 0.03 0.025" mass="0.1"/>{sites}</body></worldbody></mujoco>')
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        for i, f in enumerate(frames):
            s = model.site(f"s{i}").id
            t_ws = h.pose(data.site_xpos[s], data.site_xmat[s].reshape(3, 3))
            worst = max(worst, float(np.abs(np.linalg.inv(t_wb) @ t_ws - m.grasp_in_base(t_wb, t_wo, f)).max()))
    t = h.box_poses(1, seed=4)[0] @ frames[3]
    pre = m.pregrasp(t, h.BACK)
    return {"grasps": grasps, "base_pose": {"position": list(h.BASE_POS), "xyzw": list(h.BASE_XYZW)},
            "box_size_m": list(h.BOX), "back_m": h.BACK, "mujoco_max_abs_diff": worst,
            "end_grasp_backoff": {"along_tool_axis_m": float(np.linalg.norm(pre[:3, 3] - t[:3, 3])),
                                  "distance_to_world_z_backoff_m":
                                      float(np.linalg.norm(pre[:3, 3] - (t[:3, 3] + [0, 0, h.BACK])))}}


def reach_part(m, h, quick: bool) -> tuple[dict, dict]:
    pan = h.pan_axis_xy()
    gaps = [m.approach_gap(t, pan) for _, t in h.random_reachable_frames(300, seed=1)
            if np.hypot(*(t[:2, 3] - pan)) > 0.05]
    task = [(q, t) for q, t in h.random_reachable_frames(3000, seed=5)
            if 0.0 < t[2, 3] < 0.12 and t[0, 3] > 0.1 and t[2, 2] < -0.5][:60]
    task_ok = sum(h.reach(t)["ok"] for _, t in task)
    any_frames = h.random_reachable_frames(100, seed=1)
    any_ok = sum(h.reach(t)["ok"] for _, t in any_frames)
    frames = [h.grasp_matrix(g) for g in h.grasp_set()]
    t_wb = h.base_pose()
    n = 40 if quick else 200
    poses = h.box_poses(n, seed=0)
    first = [m.pickable(t_wb, t_wo, frames, h.reach, pan) for t_wo in poses]
    share = {str(k): float(np.mean([i is not None and i < k for i in first])) for k in (1, 3, 5)}
    counts = {str(i): int(sum(1 for f in first if f == i)) for i in range(5)}
    counts["none"] = int(sum(1 for f in first if f is None))
    import mujoco
    a = h.arm()
    d = mujoco.MjData(a["model"])
    mujoco.mj_kinematics(a["model"], d)
    roll_y = float(d.xanchor[a["model"].joint("wrist_roll").id][1])     # the arm plane at q = 0 is y = 0
    out = {"pan_axis_xy_m": pan.tolist(), "arm_plane_offset_m": abs(roll_y - float(pan[1])),
           "gap_of_reachable_frames": {"samples": len(gaps), "max_deg": max(gaps)},
           "ik_complete": {"task_frames": len(task), "task_found": int(task_ok), "random_frames": len(any_frames),
                           "random_found": int(any_ok)},
           "poses": n, "share": share, "first_grasp_counts": counts,
           "grasp_names": [g["name"] for g in h.grasp_set()]}
    if course.interpreter("isaaclab") is not None:
        q = np.array([0.3, -0.4, 0.7, 0.9, 0.2])
        t_cur, t_des = h.fk(q), h.fk(q + np.array([0.05, -0.04, 0.03, -0.02, 0.06]))
        jac = h.jacobian(q)
        lab = h.isaac_lab_dls(q, t_cur, t_des, jac, 0.05)
        e = np.r_[t_des[:3, 3] - t_cur[:3, 3], h.rotation_error(t_des[:3, :3], t_cur[:3, :3])]
        out["dls_vs_isaac_lab_max_abs_diff_rad"] = float(np.abs(lab["pose"] - (q + h.dls_step(jac, e, 0.05))).max())
    xy = np.array([p[:2, 3] for p in poses])
    return out, {"xy": xy, "first": first}


def hold_part(m, h, quick: bool) -> tuple[dict, list, dict]:
    masses = [0.05, 0.1, 0.2, 0.3, 0.4, 0.6] if not quick else [0.1, 0.4]
    rows = []
    for mu in (0.3, 0.6):
        for mass in masses:
            r = h.hold_trial(mass, mu)
            rows.append({k: v for k, v in r.items() if k != "snapshots"} | {"held": m.held(r)})
    for mass in masses:
        r = h.hold_trial(mass, 0.3, gravity=False)
        rows.append({k: v for k, v in r.items() if k != "snapshots"} | {"held": m.held(r)})
    limits = {}
    for mu in (0.3, 0.6):
        light = h.hold_trial(0.02, mu)
        limit = m.friction_limit(light["normal_end_N"], mu)
        best = m.heaviest(lambda mass: m.held(h.hold_trial(mass, mu)), 0.02, 1.0, tol=0.01)
        limits[str(mu)] = {"normal_forces_N": light["normal_end_N"], "closed_form_kg": limit, "heaviest_kg": best,
                           "ratio": best / limit}
    gif = {"held": h.hold_trial(0.1, 0.3, frames=10)["snapshots"],
           "slips": h.hold_trial(0.4, 0.3, frames=10)["snapshots"]}
    return {"squeeze_nm": 0.2, "lift_m": 0.05, "slip_tol_m": 0.002, "trials": rows, "limits": limits}, rows, gif


def drag_part(m, h) -> tuple[dict, dict]:
    c = m.critical_damping(20.0, 0.1)
    runs = {"free": h.drag_run(m.drag_force, 0.05, k=20.0, c=c),
            "wall_drag": h.drag_run(m.drag_force, 0.2),
            "wall_teleport": h.drag_run(None, 0.12, teleport=True)}
    w = np.sqrt(20.0 / runs["free"]["mass"])
    closed = 0.05 - 0.05 * (1 + w * runs["free"]["t"]) * np.exp(-w * runs["free"]["t"])
    out = {"k_N_per_m": 20.0, "critical_damping_N_s_per_m": c, "mass_kg": runs["free"]["mass"],
           "free_max_error_of_travel": float(np.abs(runs["free"]["x"] - closed).max() / 0.05),
           "wall_drag": {"final_x_m": float(runs["wall_drag"]["x"][-1]),
                         "penetration_m": runs["wall_drag"]["penetration_m"],
                         "final_speed_m_s": runs["wall_drag"]["final_speed_m_s"]},
           "wall_teleport": {"final_x_m": float(runs["wall_teleport"]["x"][-1]),
                             "penetration_m": runs["wall_teleport"]["penetration_m"],
                             "final_speed_m_s": runs["wall_teleport"]["final_speed_m_s"]}}
    return out, {"runs": runs, "closed": closed}


def main() -> None:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)

    transform = transform_part(m, h)
    reach, reach_plot = reach_part(m, h, args.quick)
    hold, rows, gif = hold_part(m, h, args.quick)
    drag, drag_plot = drag_part(m, h)
    results = {"transform": transform, "reach": reach, "hold": hold, "drag": drag}
    sources = {
        "transform": "grasp_in_base() and pregrasp() against site frames of a free MuJoCo body; tests test_ex1_*",
        "reach.gap_of_reachable_frames": "approach_gap() of MuJoCo forward kinematics for 300 random joint vectors; "
                                         "test test_ex2_every_frame_of_the_arm_has_no_gap",
        "reach.ik_complete": "helpers.reach on frames from random joint vectors; test "
                             "test_helper_reach_finds_task_frames_that_the_arm_can_take",
        "reach.share": "pickable() with the grasp set of helpers.grasp_set on random upright box poses (seed 0); "
                       "test test_ex2_a_bigger_set_picks_more_boxes",
        "hold.trials": "helpers.hold_trial: SO-101 jaws in MuJoCo, squeeze 0.2 N m, lift 5 cm, hold 1 s; "
                       "tests test_ex3_*",
        "hold.limits": "friction_limit() with the normal forces of a 0.02 kg box in the air, and heaviest() by "
                       "bisection (tolerance 0.01 kg); test test_ex3_the_heaviest_box_is_the_friction_limit",
        "drag": "helpers.drag_run: a free 0.1 kg box in MuJoCo (1 ms), drag_force() or one pose write; tests "
                "test_ext_a_critically_damped_drag_follows_the_closed_form, test_ext_a_teleport_into_a_wall_*",
    }
    if "dls_vs_isaac_lab_max_abs_diff_rad" in reach:
        sources["reach.dls_vs_isaac_lab_max_abs_diff_rad"] = ("Isaac Lab 3.0.0 DifferentialIKController, method dls; "
                                                              "test test_helper_dls_step_equals_isaac_lab")
    import mujoco
    import scipy
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions={"mujoco": mujoco.__version__, "numpy": np.__version__,
                                          "scipy": scipy.__version__})
    (out / "lesson09_grasps.json").write_text(h.grasp_json(transform["grasps"]) + "\n", encoding="utf-8")
    h.plot_grasps(transform["grasps"], h.box_poses(3, seed=7), out / "lesson09_grasp_set.png")
    h.plot_share({f"{k} grasp{'s' if k != '1' else ''}": v for k, v in reach["share"].items()}, reach_plot["xy"],
                 reach_plot["first"], out / "lesson09_share.png")
    lim = hold["limits"]["0.3"]
    h.plot_hold([r for r in rows if r["mu"] == 0.3], {"closed_form_kg": lim["closed_form_kg"],
                                                     "heaviest_kg": lim["heaviest_kg"]}, out / "lesson09_hold.png")
    frames = []
    import matplotlib
    matplotlib.use("Agg")
    from physical_ai.common import plots
    for a, b in zip(gif["held"], gif["slips"]):
        fig, axes = plots.figure(6.4, 3.4, ncols=2)
        for ax, s, title in ((axes[0], a, "0.1 kg: held"), (axes[1], b, "0.4 kg: slips")):
            box = np.array(s["box"])
            ax.fill(box[:, 0], box[:, 1], color=plots.COLORS["data"], alpha=0.6)
            for name, pts in s["jaws"].items():
                if pts:
                    p = np.array(pts)
                    ax.plot(p[:, 0], p[:, 1], "o", ms=3,
                            color=plots.COLORS["state"] if name == "fixed" else plots.COLORS["uncertainty"])
            ax.axhline(0.0, color="#555555")
            ax.set_xlim(-0.06, 0.09)
            ax.set_ylim(-0.01, 0.14)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"mu 0.3, {title}, t = {s['t']:.2f} s", fontsize=8)
        frames.append(plots.frame_of(fig))
    plots.gif(frames, out / "lesson09_hold.gif", fps=6)
    h.plot_drag(drag_plot["runs"], drag_plot["closed"], out / "lesson09_drag.png")

    print(f"wrote {path.relative_to(course.REPO)}, 4 PNG, 1 GIF and the grasp file in {out.relative_to(course.REPO)}/")
    print(f"  drag {drag}")
    print(f"  MuJoCo site difference {transform['mujoco_max_abs_diff']:.2e}")
    print(f"  gap of reachable frames {reach['gap_of_reachable_frames']}, IK {reach['ik_complete']}")
    print(f"  share {reach['share']}, first grasp {reach['first_grasp_counts']}")
    for mu, v in hold["limits"].items():
        print(f"  mu {mu}: heaviest {v['heaviest_kg']:.3f} kg, closed form {v['closed_form_kg']:.3f} kg, "
              f"ratio {v['ratio']:.3f}")


if __name__ == "__main__":
    main()
