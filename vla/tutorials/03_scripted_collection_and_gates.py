#!/usr/bin/env python3
"""Tutorial 03: collect pick-and-place demonstrations with a scripted expert and check the recording.

Concepts:
  - The expert reads the object position from the simulator, so it needs no camera. It works in eight steps: go above
    the object, go down, close, lift, go above the bin, go down, open, retreat.
  - The objects (apple, lime, pear, cube) take turns, and each start position is random. Each episode has an
    instruction, for example "put the apple in the bin".
  - One episode holds the joint states, the joint targets (the actions), the TCP pose and the object position. It also
    holds the images of three cameras (wrist, left, right) and the initial state for a replay.
  - Three checks with the names of urdf2vla (``urdf2vla/sim/collect.py``) run on the first episode:
      camera_frames_updated: no camera image stays the same while the arm moves
      first_frame_fresh: the first image does not show the scene before the reset
      label_replay: the recorded actions alone repeat the joint path within 0.02 rad and put the object into the bin

Output in ``vla/outputs/tutorial03`` (``--out`` changes the folder):
  - ``demos.hdf5`` with the group names of urdf2vla format 2, or ``demos.npz`` if h5py is missing
  - images of the first episode, ``03_summary.json``, and the first episode as ``.npz``
  - the first episode as ``.rrd`` for the Rerun viewer, if rerun-sdk is installed

Run (about one minute on a CPU; the default is 40 episodes):
    PY=third_party/mujoco_playground/.venv/bin/python
    $PY vla/tutorials/03_scripted_collection_and_gates.py --num-demos 24 --test
    pixi run --frozen python vla/tutorials/03_scripted_collection_and_gates.py --num-demos 24 --test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VLA_DIR = Path(__file__).resolve().parents[1]
if str(VLA_DIR) not in sys.path:
    sys.path.insert(0, str(VLA_DIR))

from vla_lab.control_expert import ScriptedPickPlaceExpert, TeleopSpec
from vla_lab.dataset_pipeline import (
    DemoEpisode,
    check_camera_frames_updated,
    check_first_frame_fresh,
    save_demos_hdf5,
)
from vla_lab.rerun_logger import save_vla_episode_bundle
from vla_lab.sim_env import VLATabletopEnv


def collect_scripted_demos(
    num_demos: int = 24,
    image_size: int = 64,
    seed: int = 0,
) -> Tuple[List[DemoEpisode], Dict[str, object], Dict[str, object]]:
    """Collect successful episodes with the scripted expert and check the first one.

    The loop stops at ``num_demos`` episodes or after ``max(2 * num_demos, 10)`` attempts.
    Return the episodes, the report with the checks, and the trace of the first episode for Rerun.
    """
    env = VLATabletopEnv(image_size=image_size, solver_position_iterations=32, seed=seed)
    expert = ScriptedPickPlaceExpert(TeleopSpec())
    rng = np.random.default_rng(seed)

    demos: List[DemoEpisode] = []
    first_trace: Dict[str, object] = {}
    attempts = 0
    max_attempts = max(num_demos * 2, 10)
    bin_rim_z = env.table_top_z + float(env.bin_size[2])

    while len(demos) < num_demos and attempts < max_attempts:
        obj_key = env.object_keys[attempts % len(env.object_keys)]
        ox = float(rng.uniform(env.spawn_x[0], env.spawn_x[1]))
        oy = float(rng.uniform(env.spawn_y[0], env.spawn_y[1]))
        attempts += 1

        obs = env.reset(object_key=obj_key, object_xy=(ox, oy))
        initial = env.get_initial_state()
        expert.reset(obs.tcp_pos, env.object_spec.size[2])

        states, actions, tcp_p, tcp_q, obj_p, link_p, ts = [], [], [], [], [], [], []
        imgs: Dict[str, List[np.ndarray]] = {c: [] for c in obs.images}
        held = 0
        success = False

        for step in range(180):
            ts.append(step * env.dt)
            states.append(obs.state.copy())
            tcp_p.append(obs.tcp_pos.copy())
            tcp_q.append(obs.tcp_quat_xyzw.copy())
            obj_p.append(obs.object_pos.copy())
            link_p.append(obs.link_positions.copy())
            for c, im in obs.images.items():
                imgs[c].append(im.copy())

            tcp_goal, g_cmd, done = expert.step(obs.tcp_pos, obs.object_pos, env.bin_pos, bin_rim_z)
            q_target = env.solve_ik_target(tcp_goal)
            act = np.append(q_target, g_cmd).astype(np.float32)
            actions.append(act)

            obs = env.step(act, render=True)
            held = held + 1 if env.task_success() else 0
            if held >= expert.spec.success_hold_steps:
                success = True
                break
            if done:
                break

        if success:
            ep = DemoEpisode(
                states=np.stack(states, axis=0),
                actions=np.stack(actions, axis=0),
                tcp_pos=np.stack(tcp_p, axis=0),
                tcp_quat_xyzw=np.stack(tcp_q, axis=0),
                object_pos=np.stack(obj_p, axis=0),
                images={c: np.stack(seq, axis=0) for c, seq in imgs.items()},
                object_key=obj_key,
                instruction=obs.instruction,
                initial_state=initial,
                success=True,
            )
            demos.append(ep)
            if len(demos) == 1:
                first_trace = {
                    "t": ts,
                    "states": states,
                    "actions": actions,
                    "tcp_pos": tcp_p,
                    "link_positions": link_p,
                    "object_pos": obj_p,
                    "images": imgs,
                    "object_key": obj_key,
                    "instruction": obs.instruction,
                }

    # The three checks look at the first episode only
    ep0 = demos[0]
    c_updated = check_camera_frames_updated(ep0.images, ep0.states)
    c_fresh = check_first_frame_fresh(ep0.images)

    # label_replay: start from the saved initial state and send only the recorded actions
    p0 = ep0.initial_state["object_place_pose"]
    env.reset(object_key=ep0.object_key, object_xy=(float(p0[0]), float(p0[1])), q_init=ep0.initial_state["joint_pos"])
    max_joint_err = 0.0
    replay_ok = False
    for t, act in enumerate(ep0.actions):
        o = env.step(act, render=False)
        if t + 1 < len(ep0.states):
            err = float(np.max(np.abs(o.state[:-1] - ep0.states[t + 1, :-1])))
            max_joint_err = max(max_joint_err, err)
        if env.task_success():
            replay_ok = True
    c_replay = {
        "name": "label_replay",
        "ok": max_joint_err < 0.02 and replay_ok,
        "max_joint_err_rad": round(max_joint_err, 5),
        "task_success": replay_ok,
    }

    report = {
        "saved": len(demos),
        "attempts": attempts,
        "success_rate": round(len(demos) / max(attempts, 1), 3),
        "mean_episode_len": round(float(np.mean([len(d.actions) for d in demos])), 1),
        "checks": [c_updated, c_fresh, c_replay],
    }
    return demos, report, first_trace


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-demos", type=int, default=40)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=VLA_DIR / "outputs" / "tutorial03")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("=== Tutorial 03: collect demonstrations and check the recording ===")
    demos, report, trace0 = collect_scripted_demos(args.num_demos, args.image_size, args.seed)
    h5_path = save_demos_hdf5(demos, args.out / "demos.hdf5", robot_name="franka", fps=20.0)
    bundle = save_vla_episode_bundle(trace0, args.out, "03_scripted_demo0", summary=report)

    print(
        f"  Collected {report['saved']}/{report['attempts']} demos "
        f"(success_rate={report['success_rate']:.1%}, mean_len={report['mean_episode_len']} steps)"
    )
    print(f"  Saved dataset -> {h5_path}")
    for c in report["checks"]:
        print(f"  Check {c['name']:22s}: {'OK' if c['ok'] else 'FAIL'}  {c}")

    ep0 = demos[0]
    T = len(ep0.actions)
    closed = np.flatnonzero(ep0.actions[:, -1] < 0.5)  # steps with the command "close"
    idxs = [0, int(closed[8]), int(closed[-8]), T - 1]
    cams = ("wrist_cam", "left_cam", "right_cam")
    fig, axes = plt.subplots(len(cams), len(idxs), figsize=(10.5, 7.5), dpi=120)
    titles = ["Start", "Object held", "Above the bin", "End"]
    for r, cam in enumerate(cams):
        for col, ti in enumerate(idxs):
            axes[r, col].imshow(ep0.images[cam][ti])
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            if r == 0:
                axes[r, col].set_title(f"{titles[col]} (t={ti})")
            if col == 0:
                axes[r, col].set_ylabel(cam, fontsize=10, fontweight="bold")
    fig.suptitle(f"Episode 0, three cameras: \"{ep0.instruction}\"", fontsize=12)
    fig.tight_layout()
    fig_path = args.out / "03_multicam_filmstrip.png"
    fig.savefig(fig_path)
    plt.close(fig)

    report["dataset_path"] = str(h5_path)
    report["bundle"] = bundle
    report["figure"] = str(fig_path)
    (args.out / "03_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"  Saved figure -> {fig_path}")

    if args.test:
        assert report["saved"] == args.num_demos, f"Expected {args.num_demos} demos, got {report['saved']}"
        assert report["success_rate"] >= 0.85, f"Low success rate of the expert: {report['success_rate']}"
        for c in report["checks"]:
            assert c["ok"], f"Check failed: {c}"
        print("[03][test] number of episodes, success rate of the expert, three recording checks -> PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
