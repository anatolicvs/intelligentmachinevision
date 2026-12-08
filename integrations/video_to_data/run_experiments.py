"""Run each stage of the lesson, measure it against the ground truth, write results/results.json and the figures.

Run from the repository root:

    MUJOCO_GL=egl pixi run --frozen -e pai python -m integrations.video_to_data.run_experiments

Without MUJOCO_GL=egl the script still runs; it then skips the one figure that needs a renderer.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from . import demo, export, ground, pipeline, reconstruct, retarget, scene, segment, wrench
from .geometry import keypoint_error, nearest_on_box, quat_to_mat, rotation_angle

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"
DEPTH_NOISE = (0.0, 0.002, 0.005, 0.010)  # standard deviation of the depth noise, meters
SEEDS = (0, 1, 2)
SQUEEZES = tuple(np.round(np.arange(0.0, 0.0201, 0.002), 3))  # the correction: both pads move in by this much


def rounded(value, digits: int = 4):
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return rounded(value.tolist(), digits)
    return value


def true_rotations(truth: dict) -> np.ndarray:
    return np.stack([quat_to_mat(q) for q in truth["box_quat"]])


# ------------------------------------------------------------------------------------------------ stage 0


def exp_demo(truth: dict, video: dict) -> dict:
    contact = truth["contact_force"].max(axis=1) > 0
    steps = np.flatnonzero(contact)
    return {
        "control_steps": len(truth["t"]), "control_rate_hz": 1.0 / demo.CONTROL_DT,
        "video_frames": len(video["rgb"]), "video_rate_hz": float(video["fps"]),
        "image_size": [scene.IMAGE_HEIGHT, scene.IMAGE_WIDTH],
        "lift_cm": (truth["box_pos"][:, 2].max() - truth["box_pos"][0, 2]) * 100,
        "carry_cm": (truth["box_pos"][-1, 1] - truth["box_pos"][0, 1]) * 100,
        "contact_first_step": int(steps[0]), "contact_last_step": int(steps[-1]), "contact_steps": int(contact.sum()),
        "mean_grip_force_n": {f: float(truth["contact_force"][contact, i].mean()) for i, f in enumerate(demo.FINGERS)},
        "max_tilt_deg": float(max(np.degrees(rotation_angle(np.eye(3), r)) for r in true_rotations(truth))),
    }


# ------------------------------------------------------------------------------------------------ stage 1


def exp_segment(p: dict, truth: dict) -> dict:
    true_contact = truth["contact_force"].max(axis=1) > 0
    rate = 1.0 / demo.CONTROL_DT
    # The same rule on a mask with a break of 14 frames and a break of 15 frames (frames at 30 Hz).
    mask = np.ones(100, dtype=bool)
    mask[20:34] = False
    mask[60:75] = False
    filled = segment.fill_gaps(mask, segment.GAP_FRAMES)
    return {
        "threshold_m": segment.THRESHOLD, "rate_hz": rate,
        "gap_frames_at_this_rate": int(round(segment.GAP_FRAMES / 30.0 * rate)),
        "min_frames_at_this_rate": int(round(segment.MIN_FRAMES / 30.0 * rate)),
        "clips": p["clips"], "clip_frames": int(p["clip_mask"].sum()),
        "true_contact_frames": int(true_contact.sum()),
        "iou_clip_vs_true_contact": segment.interval_iou(p["clip_mask"], true_contact),
        "contact_frames_from_3mm_rule": int(p["demo_contact"].sum()),
        "iou_3mm_rule_vs_true_contact": segment.interval_iou(p["demo_contact"], true_contact),
        "gap_of_14_frames_bridged": bool(filled[20:34].all()),
        "gap_of_15_frames_bridged": bool(filled[60:75].all()),
    }


# ------------------------------------------------------------------------------------------------ stage 2


def exp_reconstruct(video: dict, truth: dict) -> dict:
    frames = video["frame_index"]
    true_rot = true_rotations(truth)[frames]
    true_kp, true_pos = truth["keypoints"][frames], truth["box_pos"][frames]
    names = list(scene.HAND_MARKERS + scene.BOX_MARKERS)
    out = {"markers": names, "by_depth_noise": {}}
    shape_without_scale = 3.7 * np.array([scene.BOX_MARKER_LOCAL[n] for n in scene.BOX_MARKERS])
    for sigma in DEPTH_NOISE:
        rows = []
        for seed in SEEDS:
            raw = reconstruct.reconstruct(video, sigma, seed)
            rec = reconstruct.fill_hidden(raw)
            err = np.linalg.norm(rec["keypoints"] - true_kp, axis=-1)
            pos_err = np.linalg.norm(rec["box_pos"] - true_pos, axis=1)
            rot_err = np.array([np.degrees(rotation_angle(a, b)) for a, b in zip(rec["box_rot"], true_rot)])
            pos_s = reconstruct.smooth_tracks(rec["box_pos"], pipeline.SMOOTH_WINDOW)
            rot_s = reconstruct.smooth_rotations(rec["box_rot"], pipeline.SMOOTH_WINDOW)
            box_index = [names.index(n) for n in scene.BOX_MARKERS]
            scale = np.array([reconstruct.metric_scale(shape_without_scale, rec["keypoints"][f, box_index])
                              for f in range(len(frames))])
            # A hand tracker with one camera: right shape, wrong distance. Put the hand 5 cm too far along its ray.
            hand_index = [names.index(n) for n in ("thumb", "index", "wrist")]
            before, after = [], []
            for f in range(len(frames)):
                true_cam = (true_kp[f, hand_index] - video["cam_pos"]) @ video["cam_rot"]
                ray = true_cam.mean(axis=0) / np.linalg.norm(true_cam.mean(axis=0))
                guess = true_cam + 0.05 * ray
                seen_depth = ((rec["keypoints"][f, hand_index] - video["cam_pos"]) @ video["cam_rot"])[:, 2]
                moved, _ = reconstruct.align_along_ray(guess, seen_depth)
                before.append(np.linalg.norm(guess - true_cam, axis=1).mean())
                after.append(np.linalg.norm(moved - true_cam, axis=1).mean())
            rows.append({
                "keypoint_error_seen_mm": np.nanmean(err[raw["visible"]]) * 1e3,
                "keypoint_error_hidden_mm": np.nanmean(err[rec["filled"]]) * 1e3,
                "box_position_error_mm": pos_err.mean() * 1e3, "box_position_error_max_mm": pos_err.max() * 1e3,
                "box_rotation_error_deg": rot_err.mean(), "box_rotation_error_max_deg": rot_err.max(),
                "box_position_error_smoothed_mm": np.linalg.norm(pos_s - true_pos, axis=1).mean() * 1e3,
                "box_rotation_error_smoothed_deg": np.mean([np.degrees(rotation_angle(a, b)) for a, b in zip(rot_s, true_rot)]),
                "scale_error_percent": np.abs(scale * 3.7 - 1.0).mean() * 100,
                "hand_error_before_ray_shift_mm": np.mean(before) * 1e3,
                "hand_error_after_ray_shift_mm": np.mean(after) * 1e3,
            })
        out["by_depth_noise"][f"{sigma * 1e3:g}mm"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    clean = reconstruct.reconstruct(video, 0.0)
    reproj = [np.linalg.norm(reconstruct.project((true_kp[f, i] - video["cam_pos"]) @ video["cam_rot"], video["K"])
                             - clean["pixels"][f, i])
              for f in range(len(frames)) for i in range(len(names)) if clean["visible"][f, i]]
    out["share_of_frames_seen"] = dict(zip(names, clean["visible"].mean(axis=0)))
    out["reprojection_error_px"] = {"mean": float(np.mean(reproj)), "max": float(np.max(reproj))}
    out["focal_length_px"] = float(video["K"][0, 0])
    out["seeds"] = list(SEEDS)
    return out


# ------------------------------------------------------------------------------------------------ stage 3


def exp_retarget(p: dict) -> dict:
    kin = retarget.GripperKinematics()
    ret, contact = p["retarget"], p["demo_contact"]
    gaps = []
    for t in np.flatnonzero(contact):
        points = kin.forward(p["q_ref"][t])
        for name in ("tip_pad_l", "tip_pad_r"):
            local = p["box_rot"][t].T @ (points[name] - p["box_pos"][t])
            gaps.append(nearest_on_box(local, scene.BOX_HALF)[2])
    speed = np.abs(np.diff(p["q_ref"], axis=0)).max(axis=0) / demo.CONTROL_DT
    return {
        "joints": list(scene.GRIPPER_JOINTS),
        "pad_error_mm": {k: float(ret["residual"][k].mean() * 1e3) for k in ("tip_pad_l", "tip_pad_r")},
        "pad_error_max_mm": float(max(ret["residual"][k].max() for k in ("tip_pad_l", "tip_pad_r")) * 1e3),
        "wrist_error_mm": float(ret["residual"]["wrist"].mean() * 1e3),
        "iterations_mean": float(ret["iterations"].mean()), "iterations_max": int(ret["iterations"].max()),
        "max_joint_speed": dict(zip(scene.GRIPPER_JOINTS, speed)),
        "largest_share_of_speed_limit": float((speed / scene.GRIPPER_MAX_SPEED).max()),
        "steps_outside_joint_limits": int(((p["q_ref"] < scene.GRIPPER_LOWER - 1e-9) | (p["q_ref"] > scene.GRIPPER_UPPER + 1e-9)).sum()),
        "pad_to_box_gap_in_contact_frames_mm": {"mean": float(np.mean(gaps) * 1e3), "min": float(np.min(gaps) * 1e3)},
        "human_tip_radius_mm": scene.TIP_RADIUS * 1e3,
    }


# ------------------------------------------------------------------------------------------------ stage 4


def slide_experiment(directions: np.ndarray) -> dict:
    """Two contacts pinch a box. One of them slides around the box. What do the two kinds of reward say?"""
    hx, hy = scene.BOX_HALF[0], scene.BOX_HALF[1]
    thumb_p, thumb_n = np.array([0.0, -hy, 0.0]), np.array([0.0, 1.0, 0.0])
    demo_points = np.array([thumb_p, [0.0, hy, 0.0]])
    demo_normals = np.array([thumb_n, [0.0, -1.0, 0.0]])
    demo_print = wrench.support(directions, demo_points, demo_normals, scene.BOX_RADIUS)
    arc = np.linspace(-0.06, 0.06, 241)
    cws, location = [], []
    for s in arc:
        if abs(s) <= hx:  # still on the face of the demonstration
            point, normal = np.array([s, hy, 0.0]), np.array([0.0, -1.0, 0.0])
        else:  # around the corner, on a side face
            point, normal = np.array([np.sign(s) * hx, hy - (abs(s) - hx), 0.0]), np.array([-np.sign(s), 0.0, 0.0])
        points, normals = np.array([thumb_p, point]), np.array([thumb_n, normal])
        cws.append(wrench.cws_reward(demo_print, wrench.support(directions, points, normals, scene.BOX_RADIUS)))
        location.append(wrench.location_reward(demo_points, points))
    cws, location = np.array(cws), np.array(location)
    pick = lambda s: int(np.argmin(np.abs(arc - s)))  # noqa: E731
    return {"arc_m": arc, "cws": cws, "location": location, "corner_m": hx,
            "samples": {f"{s * 100:g}cm": {"cws": float(cws[pick(s)]), "location": float(location[pick(s)])}
                        for s in (0.0, 0.01, 0.02, 0.029, 0.031, 0.04)}}


def exp_wrench(p: dict, sim: ground.RobotSim) -> tuple[dict, dict]:
    directions = p["directions"]
    slide = slide_experiment(directions)
    hold = sim.rollout(p["q_ref"], p["box_pos"], p["box_rot"], p["prints"], directions, ground.squeeze(0.012), 0.0)
    step = int(np.flatnonzero(p["demo_contact"])[len(np.flatnonzero(p["demo_contact"])) // 2])
    human = (p["contact_points"][step], p["contact_normals"][step])
    robot = (hold["contact_points"][step], hold["contact_normals"][step])
    pad_centers = (np.array([[0.0, -scene.BOX_HALF[1], 0.01], [0.0, scene.BOX_HALF[1], 0.01]]),
                   np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]))
    one_side = (robot[0][:ground.PAD_SLOTS], robot[1][:ground.PAD_SLOTS])
    human_print = wrench.support(directions, *human, scene.BOX_RADIUS)
    table = {}
    for name, (points, normals) in (("human_three_fingertips", human), ("robot_two_flat_pads", robot),
                                    ("two_point_contacts", pad_centers), ("robot_one_pad_only", one_side)):
        active = np.linalg.norm(normals, axis=1) > wrench.ACTIVE
        fingerprint = wrench.support(directions, points, normals, scene.BOX_RADIUS)
        table[name] = {
            "contacts": int(active.sum()),
            "directions_covered": float(np.mean(fingerprint > 0.01)),
            "epsilon_exact": wrench.epsilon_exact(points, normals, scene.BOX_RADIUS),
            "epsilon_sampled": wrench.epsilon_sampled(fingerprint),
            "cws_code_form": wrench.cws_reward(human_print, fingerprint),
            "cws_report_form": wrench.cws_reward_report(human_print, fingerprint),
            "cws_report_form_exponent": float(-np.log(max(wrench.cws_reward_report(human_print, fingerprint), 1e-300))),
            "missed": wrench.missed_contact(human_print, fingerprint),
            "location_reward": wrench.location_reward(human[0][np.linalg.norm(human[1], axis=1) > 0], points[active]),
        }
    epsilon = {str(n): wrench.epsilon_sampled(wrench.support(wrench.sample_directions(n), *human, scene.BOX_RADIUS))
               for n in (64, 512, 4096, 32768)}
    friction = {}
    for mu in (0.1, 0.5):
        a = wrench.support(directions, *human, scene.BOX_RADIUS, mu)
        b = wrench.support(directions, *robot, scene.BOX_RADIUS, mu)
        friction[str(mu)] = {"cws_code_form": wrench.cws_reward(a, b), "epsilon_exact_human": wrench.epsilon_exact(*human, scene.BOX_RADIUS, mu)}
    result = {"directions": len(directions), "cone_edges": wrench.NUM_EDGES, "friction": wrench.FRICTION,
              "tolerance": wrench.TOLERANCE, "variance": wrench.VARIANCE, "object_radius_m": scene.BOX_RADIUS,
              "slide": slide["samples"], "step_of_table": step, "embodiments": table,
              "epsilon_sampled_by_number_of_directions": epsilon, "epsilon_exact_human": table["human_three_fingertips"]["epsilon_exact"],
              "by_friction": friction}
    return result, slide


# ------------------------------------------------------------------------------------------------ stage 5


def against_truth(rollout: dict, truth: dict) -> dict:
    rot = true_rotations(truth)
    err = np.array([keypoint_error(rollout["box_pos"][k], rollout["box_rot"][k], truth["box_pos"][k], rot[k])
                    for k in range(len(rot))])
    return {"true_keypoint_error_cm": float(err.mean() * 100), "true_final_position_error_cm":
            float(np.linalg.norm(rollout["box_pos"][-1] - truth["box_pos"][-1]) * 100)}


def sweep(p: dict, sim: ground.RobotSim, voc_scales, truth: dict | None = None) -> list[dict]:
    rows = []
    for voc in voc_scales:
        for s in SQUEEZES:
            roll = sim.rollout(p["q_ref"], p["box_pos"], p["box_rot"], p["prints"], p["directions"], ground.squeeze(s), voc)
            row = {"squeeze_mm": float(s * 1e3), **ground.summarize(roll)}
            if truth is not None:
                row.update(against_truth(roll, truth))
            rows.append(row)
    return rows


def choices(rows: list[dict]) -> dict:
    """For each helper strength: which squeeze does each reward like best, and does that squeeze work alone?"""
    alone = {r["squeeze_mm"]: r for r in rows if r["voc_scale"] == 0.0}
    out = {}
    for voc in sorted({r["voc_scale"] for r in rows}, reverse=True):
        candidates = [r for r in rows if r["voc_scale"] == voc]
        entry = {}
        for key in ("reward_object_only", "reward_with_contact"):
            best = ground.best_residual(candidates, key)
            entry[key] = {"squeeze_mm": best["squeeze_mm"], "reward": best[key],
                          "solved_without_helper": alone[best["squeeze_mm"]]["solved"],
                          "keypoint_error_without_helper_cm": alone[best["squeeze_mm"]]["keypoint_error_cm"],
                          "max_normal_force_n": alone[best["squeeze_mm"]]["max_normal_force_n"]}
        spread = lambda k: max(c[k] for c in candidates) - min(c[k] for c in candidates)  # noqa: E731
        entry["reward_spread"] = {"object_term_weighted": WEIGHT_OBJECT * spread("object_reward"),
                                  "with_contact": spread("reward_with_contact")}
        out[f"{voc:g}"] = entry
    return out


WEIGHT_OBJECT = ground.WEIGHTS["object"]


def exp_ground(p: dict, sim: ground.RobotSim, truth: dict) -> tuple[dict, list[dict]]:
    rows = sweep(p, sim, ground.VOC_SCHEDULE, truth)
    get = lambda s, v: next(r for r in rows if r["squeeze_mm"] == s and r["voc_scale"] == v)  # noqa: E731
    one_pad = {}
    for voc in (1.0, 0.0):
        roll = sim.rollout(p["q_ref"], p["box_pos"], p["box_rot"], p["prints"], p["directions"],
                           np.array([0.0, 0.0, 0.0, 0.0, 0.012, -0.02]), voc)
        one_pad[f"{voc:g}"] = ground.summarize(roll)
    keys = ("squeeze_mm", "voc_scale", "solved", "completion", "keypoint_error_cm", "true_keypoint_error_cm", "object_reward",
            "cws", "cws_in_contact", "missed", "unintended", "max_normal_force_n", "mean_helper_force_n",
            "reward_object_only", "reward_with_contact")
    result = {
        "helper_gains": ground.VOC_GAINS, "helper_schedule": list(ground.VOC_SCHEDULE), "weights": ground.WEIGHTS,
        "success_rule": {"position_m": ground.FAIL_POSITION, "rotation_deg": ground.FAIL_ROTATION_DEG,
                         "solved_when_completion_above": ground.SOLVED_RATIO},
        "open_loop_no_helper": get(0.0, 0.0), "open_loop_full_helper": get(0.0, 1.0),
        "squeeze_12mm_no_helper": get(12.0, 0.0), "squeeze_12mm_full_helper": get(12.0, 1.0),
        "smallest_squeeze_solved_without_helper_mm": min(r["squeeze_mm"] for r in rows if r["voc_scale"] == 0.0 and r["solved"]),
        "one_pad_pushes": one_pad,
        "choice_by_helper_strength": choices(rows),
        "sweep": [{k: r[k] for k in keys} for r in rows if r["voc_scale"] in (1.0, 0.25, 0.0)],
    }
    return result, rows


def exp_noise(video: dict, truth: dict, sim: ground.RobotSim) -> dict:
    """The whole chain for each depth noise and seed. The contact reward picks the squeeze while the helper is on."""
    out = {}
    for sigma in DEPTH_NOISE:
        runs = []
        for seed in SEEDS:
            p = pipeline.run(video, sigma, seed)
            with_helper = sweep(p, sim, (1.0,))
            entry = {"seed": seed}
            for key in ("reward_with_contact", "reward_object_only"):
                best = ground.best_residual(with_helper, key)
                roll = sim.rollout(p["q_ref"], p["box_pos"], p["box_rot"], p["prints"], p["directions"],
                                   ground.squeeze(best["squeeze_mm"] / 1e3), 0.0)
                summary = ground.summarize(roll)
                entry[key] = {"squeeze_mm": best["squeeze_mm"], "solved": summary["solved"],
                              "max_normal_force_n": summary["max_normal_force_n"], **against_truth(roll, truth)}
            open_loop = sim.rollout(p["q_ref"], p["box_pos"], p["box_rot"], p["prints"], p["directions"], None, 0.0)
            entry["open_loop"] = {"solved": ground.summarize(open_loop)["solved"], **against_truth(open_loop, truth)}
            runs.append(entry)
        out[f"{sigma * 1e3:g}mm"] = {
            "runs": runs,
            **{f"solved_{k}": int(sum(r[k]["solved"] for r in runs)) for k in ("reward_with_contact", "reward_object_only", "open_loop")},
            **{f"true_keypoint_error_cm_{k}": float(np.mean([r[k]["true_keypoint_error_cm"] for r in runs]))
               for k in ("reward_with_contact", "reward_object_only", "open_loop")},
            "mean_force_n_reward_with_contact": float(np.mean([r["reward_with_contact"]["max_normal_force_n"] for r in runs])),
            "mean_force_n_reward_object_only": float(np.mean([r["reward_object_only"]["max_normal_force_n"] for r in runs])),
        }
    return out


# ------------------------------------------------------------------------------------------------ stage 6


def exp_export(p: dict, sim: ground.RobotSim) -> dict:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return {"skipped": "pyarrow is not in this environment"}
    roll = sim.rollout(p["q_ref"], p["box_pos"], p["box_rot"], p["prints"], p["directions"], ground.squeeze(0.012), 0.0)
    with tempfile.TemporaryDirectory() as folder:
        export.write_episode(roll, Path(folder), fps=int(round(1.0 / demo.CONTROL_DT)))
        back = export.read_episode(Path(folder))
        files = {str(f.relative_to(folder)): f.stat().st_size for f in sorted(Path(folder).rglob("*")) if f.is_file()}
    return {"layout": back["info"]["codebase_version"], "rows": back["rows"], "fps": back["info"]["fps"],
            "columns": back["columns"], "state_size": int(back["state"].shape[1]), "action_size": int(back["action"].shape[1]),
            "files_bytes": files, "largest_action_difference_after_read": float(np.abs(back["action"] - roll["command"]).max()),
            "episode_solved": ground.summarize(roll)["solved"]}


# ------------------------------------------------------------------------------------------------ figures


def figures(video: dict, truth: dict, p: dict, recon_result: dict, slide: dict, rows: list[dict], sim: ground.RobotSim) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    made = []
    blue, orange, gray, green = "#1f6fb2", "#d9731a", "#6b6b6b", "#2e8b57"

    # 1. What the camera saw, and what stage 2 found in it.
    picks = np.linspace(0, len(video["rgb"]) - 1, 5).astype(int)
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.5))
    for ax, f in zip(axes, picks):
        ax.imshow(video["rgb"][f])
        seen = p["recon"]["visible"][f]
        ax.scatter(p["recon"]["pixels"][f, seen, 0], p["recon"]["pixels"][f, seen, 1], s=60, facecolors="none", edgecolors="white", linewidths=1.2)
        ax.set_title(f"t = {f / float(video['fps']):.1f} s", fontsize=9)
        ax.axis("off")
    fig.suptitle("The synthetic video. White circles: the keypoints that the color test found.", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "video_keypoints.png", dpi=110)
    plt.close(fig)
    made.append("video_keypoints.png")

    # 2. Reconstruction against the truth.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    t = truth["t"]
    ax1.plot(t, truth["box_pos"][:, 2] * 100, color=gray, lw=3, alpha=0.5, label="height, truth")
    ax1.plot(p["times"], p["box_pos"][:, 2] * 100, color=blue, lw=1.3, label="height, from the video")
    ax1.plot(t, truth["box_pos"][:, 1] * 100, color=gray, lw=3, alpha=0.5, ls="--", label="sideways, truth")
    ax1.plot(p["times"], p["box_pos"][:, 1] * 100, color=orange, lw=1.3, label="sideways, from the video")
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("position of the box (cm)")
    ax1.legend(fontsize=8)
    ax1.set_title("Stage 2: path of the box (depth noise 2 mm)", fontsize=10)
    labels = list(recon_result["by_depth_noise"])
    x = np.arange(len(labels))
    ax2.bar(x - 0.2, [recon_result["by_depth_noise"][k]["box_position_error_mm"] for k in labels], 0.4, color=blue, label="each frame alone")
    ax2.bar(x + 0.2, [recon_result["by_depth_noise"][k]["box_position_error_smoothed_mm"] for k in labels], 0.4, color=green, label="after the moving average")
    ax2.set_xticks(x, [k.replace("mm", " mm") for k in labels])
    ax2.set_xlabel("depth noise (standard deviation)")
    ax2.set_ylabel("mean position error of the box (mm)")
    ax2.legend(fontsize=8)
    ax2.set_title("Error grows with the depth noise", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "reconstruction_error.png", dpi=110)
    plt.close(fig)
    made.append("reconstruction_error.png")

    # 3. Where a contact is, against what a contact can do.
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(slide["arc_m"] * 100, slide["location"], color=orange, lw=2, label="reward from the place of the contact")
    ax.plot(slide["arc_m"] * 100, slide["cws"], color=blue, lw=2, label="contact wrench reward")
    for c in (-slide["corner_m"], slide["corner_m"]):
        ax.axvline(c * 100, color=gray, ls=":", lw=1)
    ax.text(slide["corner_m"] * 100 + 0.1, 0.5, "corner of\nthe box", fontsize=8, color=gray)
    ax.set_xlabel("distance of the robot contact from the human contact, along the surface (cm)")
    ax.set_ylabel("reward")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(fontsize=8, loc="lower center")
    ax.set_title("Stage 4: one contact of a pinch slides around the box", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "wrench_vs_location.png", dpi=110)
    plt.close(fig)
    made.append("wrench_vs_location.png")

    # 4. The sweep of stage 5.
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, voc, title in zip(axes, (1.0, 0.0), ("Helper on (strength 1)", "Helper off (strength 0)")):
        part = [r for r in rows if r["voc_scale"] == voc]
        x = [r["squeeze_mm"] for r in part]
        ax.plot(x, [r["object_reward"] for r in part], "o-", color=orange, label="object term (does the box follow?)")
        ax.plot(x, [r.get("cws_in_contact", 0.0) for r in part], "s-", color=blue, label="contact wrench term (do the contacts agree?)")
        ax.plot(x, [r["unintended"] for r in part], "^:", color=gray, label="penalty: contact that the human did not make")
        solved = [r["squeeze_mm"] for r in part if r["solved"]]
        if voc == 0.0 and solved:
            ax.axvspan(min(solved) - 1, max(solved) + 1, color=green, alpha=0.12, label="the robot alone moves the box")
        ax.set_xlabel("correction: both pads move in by (mm)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, loc="center right")
    axes[0].set_ylabel("mean over the clip")
    fig.suptitle("Stage 5: what each reward term says about each correction", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "grounding_sweep.png", dpi=110)
    plt.close(fig)
    made.append("grounding_sweep.png")

    # 5. Pictures of the robot replay. This one needs a renderer.
    try:
        import mujoco

        renderer = mujoco.Renderer(sim.model, scene.IMAGE_HEIGHT, scene.IMAGE_WIDTH)
    except Exception as error:  # noqa: BLE001 - no renderer on this machine
        print(f"no renderer, replay_frames.png skipped: {type(error).__name__}")
        return made
    steps = [0, 30, 55, 80, len(p["times"]) - 1]
    fig, axes = plt.subplots(2, len(steps), figsize=(13, 4.6))
    for row, (amount, label) in enumerate(((0.0, "retargeted motion alone"), (0.012, "with a 12 mm squeeze"))):
        roll = sim.rollout(p["q_ref"], p["box_pos"], p["box_rot"], None, None, ground.squeeze(amount), 0.0)
        for ax, k in zip(axes[row], steps):
            sim.data.qpos[:3], sim.data.qpos[3:7] = roll["box_pos"][k], roll["box_quat"][k]
            sim.data.qpos[sim.qpos_index] = roll["gripper_q"][k]
            mujoco.mj_forward(sim.model, sim.data)
            renderer.update_scene(sim.data, camera="cam")
            ax.imshow(renderer.render())
            ax.set_title(f"{label}, t = {k * demo.CONTROL_DT:.1f} s", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "replay_frames.png", dpi=110)
    plt.close(fig)
    made.append("replay_frames.png")
    made.append(replay_gif(p, sim, renderer))
    renderer.close()
    return made


def replay_gif(p: dict, sim: ground.RobotSim, renderer) -> str:
    """An animation of the robot: left the retargeted motion alone, right with a squeeze of 12 mm."""
    import mujoco
    from PIL import Image

    rolls = [sim.rollout(p["q_ref"], p["box_pos"], p["box_rot"], None, None, ground.squeeze(a), 0.0) for a in (0.0, 0.012)]
    frames = []
    for k in range(0, len(p["times"]), 2):
        pair = []
        for roll in rolls:
            sim.data.qpos[:3], sim.data.qpos[3:7] = roll["box_pos"][k], roll["box_quat"][k]
            sim.data.qpos[sim.qpos_index] = roll["gripper_q"][k]
            mujoco.mj_forward(sim.model, sim.data)
            renderer.update_scene(sim.data, camera="cam")
            pair.append(renderer.render().copy())
        pair.insert(1, np.full((scene.IMAGE_HEIGHT, 4, 3), 255, dtype=np.uint8))
        frames.append(Image.fromarray(np.concatenate(pair, axis=1)).quantize(colors=48))
    frames[0].save(FIGURES / "replay.gif", save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    return "replay.gif"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    import mujoco

    start = time.time()
    video, truth = demo.load_video(), demo.load_truth()
    sim = ground.RobotSim()
    p = pipeline.run(video)
    results = {"versions": {"mujoco": mujoco.__version__, "numpy": np.__version__},
               "defaults": {"depth_noise_m": 0.002, "seed": 0, "smooth_window_frames": pipeline.SMOOTH_WINDOW}}
    results["demo"] = exp_demo(truth, video)
    results["segment"] = exp_segment(p, truth)
    results["reconstruct"] = exp_reconstruct(video, truth)
    results["retarget"] = exp_retarget(p)
    results["wrench"], slide = exp_wrench(p, sim)
    results["ground"], rows = exp_ground(p, sim, truth)
    results["noise"] = exp_noise(video, truth, sim)
    results["export"] = exp_export(p, sim)
    if not args.no_figures:
        results["figures"] = figures(video, truth, p, results["reconstruct"], slide, rows, sim)
    results["seconds"] = round(time.time() - start, 1)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(rounded(results), indent=1) + "\n")
    print(f"wrote {RESULTS / 'results.json'} in {results['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
