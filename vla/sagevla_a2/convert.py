"""Convert the SO-101 expert demonstrations to the LeRobot v3.0 data set that SageVLA-A2 fine-tuning reads (ours).

Runs in the lesson environment ($SVLA/venv), from the repository root:

    python -m vla.sagevla_a2.convert --demos DIR --out-root $SVLA/lerobot

Input: the episode files of collect.py (format of vla/nemotron_vla/data.py: obs, actions, images_side,
images_wrist_cam). Output: $out-root/<pins.DATASET_REPO_ID> with robot_type pins.ROBOT_TYPE, plus
meta/episodes_language.jsonl (Memory / Scene / Subtask segments, see `segments`).

State and action in one unit system (radians, relative to the hover pose of the task):
  state  = obs[0:6]                                       (the task observes qpos - hover, plus sensor noise)
  action = clip(a * scale + hover, ctrl range) - hover    (the joint target that the PD actuators track)
So the upstream `delta` mode (action - state on the 5 arm joints) is a joint-target offset in radians.
The deployment maps a predicted target back with a = target / scale (`action_to_env`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time

import numpy as np

from . import pins

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
TABLE_Z = 0.018          # cube centre at rest (Playground so101 task.py, object_pos_range z)
LIFT_Z = 0.05            # the cube counts as lifted above this centre height
NEAR_CUBE = 0.02         # m: gripper -> cube distance (obs[12:15]) that starts the grasp segment


def env_to_action(a: np.ndarray) -> np.ndarray:
    """Raw policy action of the task (N, 6) -> joint target relative to the hover pose (N, 6)."""
    scale, hover = np.asarray(pins.ACTION_SCALE), np.asarray(pins.HOVER)
    lo, hi = np.asarray(pins.CTRL_RANGE).T
    return (np.clip(a * scale + hover, lo, hi) - hover).astype(np.float32)


def action_to_env(target: np.ndarray) -> np.ndarray:
    """Inverse of env_to_action inside the actuator range: the task computes ctrl = a * scale + hover."""
    return (np.asarray(target, np.float64) / np.asarray(pins.ACTION_SCALE)).astype(np.float32)


def cube_positions(obs: np.ndarray, goal: str) -> np.ndarray:
    """Cube centre in the world for each step: obs[15:18] is goal - cube (checked against the outcome)."""
    return np.asarray(pins_goals()[goal])[None] - obs[:, 15:18]


def pins_goals() -> dict:
    from vla.nemotron_vla import pins as nv  # noqa: PLC0415  (numpy-free constants)
    return nv.SO101_GOALS


def segments(obs: np.ndarray, goal: str) -> list[dict]:
    """Three Memory / Scene / Subtask segments from the expert trajectory (our rule, not upstream).

    reach: until the gripper is within NEAR_CUBE of the cube; lift: until the cube centre passes LIFT_Z;
    move: the rest. (The PPO expert closes its gripper target from the first step, so the gripper target
    does not mark the grasp.) Only the last Subtask names the side. The Scene never names the goal.
    """
    n = len(obs)
    near = np.flatnonzero(np.linalg.norm(obs[:, 12:15], axis=1) < NEAR_CUBE)
    t_grasp = int(near[0]) if len(near) else n
    z = cube_positions(obs, goal)[:, 2]
    up = np.flatnonzero((z > LIFT_Z) & (np.arange(n) >= t_grasp))
    t_lift = int(up[0]) if len(up) else n
    cuts = [0, max(1, t_grasp), max(t_grasp + 1, t_lift), n]
    cuts = [min(c, n) for c in cuts]
    texts = [("move the gripper to the cube", "The cube lies on the table in front of the arm."),
             ("grasp the cube and lift it", "The gripper is at the cube on the table."),
             (f"move the cube to the {goal} and hold it there", "The gripper holds the cube above the table.")]
    out = []
    for (start, end), (action_text, scene) in zip(zip(cuts[:-1], cuts[1:]), texts):
        if end > start:
            out.append({"start_frame": start, "end_frame": end, "action_text": action_text, "scene_caption": scene})
    return out


def psnr_of_first_episode(root: pathlib.Path, npz: pathlib.Path) -> dict:
    """PSNR (dB) of the decoded mp4 frames of episode 0 against the raw renders: the gap that video adds."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415

    from vla.nemotron_vla import data  # noqa: PLC0415

    ds = LeRobotDataset(str(root.relative_to(root.parent.parent)), root=root)
    arrays, _ = data.load(npz)
    out = {}
    for cam in pins.CAMERAS:
        errs = []
        for s in range(0, len(arrays["obs"]), 25):
            decoded = ds[s][f"observation.images.{cam}"].permute(1, 2, 0).numpy() * 255.0
            errs.append(np.mean((decoded - arrays[f"images_{cam}"][s].astype(np.float64)) ** 2))
        out[cam] = round(float(10 * np.log10(255.0 ** 2 / max(np.mean(errs), 1e-12))), 2)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demos", required=True, help="folder of collect.py: demos.json and episodes/")
    parser.add_argument("--out-root", default=str(pins.LEROBOT_HOME))
    parser.add_argument("--repo-id", default=pins.DATASET_REPO_ID)
    parser.add_argument("--max-episodes", type=int, default=0, help="0: all successful episodes")
    parser.add_argument("--threads", type=int, default=16, help="image writer threads")
    args = parser.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415  (upstream, CC BY-NC-SA 4.0)

    from vla.nemotron_vla import data  # noqa: PLC0415  (numpy only)
    from vla.nemotron_vla import pins as nv  # noqa: PLC0415

    demos = pathlib.Path(args.demos)
    meta = json.loads((demos / "demos.json").read_text())
    episodes = [r for r in meta["episodes"] if r["success"]]
    if args.max_episodes:
        episodes = episodes[: args.max_episodes]
    root = pathlib.Path(args.out_root) / args.repo_id
    if root.exists():
        shutil.rmtree(root)
    image = (nv.SO101_IMAGE, nv.SO101_IMAGE, 3)
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": list(JOINTS)},
        "action": {"dtype": "float32", "shape": (6,), "names": list(JOINTS)},
        # Video, not image: the history clip of upstream reads the head camera from an mp4
        # (context_sampling_sagevla_a2.py:98-103 raises for an image feature). LeRobot encodes AV1 (crf 30).
        **{f"observation.images.{cam}": {"dtype": "video", "shape": image, "names": ["height", "width", "channels"]}
           for cam in pins.CAMERAS},
    }
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=pins.FPS, features=features, root=root,
                               robot_type=pins.ROBOT_TYPE, use_videos=True, image_writer_threads=args.threads)
    language, sources, t = [], [], time.time()
    cube_check = []
    for k, rec in enumerate(episodes):
        arrays, emeta = data.load(demos / "episodes" / f"ep_{rec['episode']:04d}.npz")
        goal = emeta["goal"]
        obs, act = arrays["obs"], env_to_action(arrays["actions"])
        instruction = nv.SO101_INSTRUCTIONS[goal]
        cube_check.append(float(np.linalg.norm(cube_positions(obs[-1:], goal)[0] - np.asarray(rec["cube"]))))
        for s in range(len(obs)):
            ds.add_frame({"observation.state": obs[s, :6].astype(np.float32), "action": act[s],
                          **{f"observation.images.{cam}": arrays[f"images_{cam}"][s] for cam in pins.CAMERAS},
                          "task": instruction})
        ds.save_episode()
        language.append({"episode_index": k, "action_config": segments(obs, goal)})
        sources.append({"episode_index": k, "source_episode": rec["episode"], "goal": goal, "seed": rec["seed"],
                        "digest": rec["digest"]})
        if k % 25 == 0:
            print(f"[convert] {k + 1}/{len(episodes)} episodes, {time.time() - t:.0f} s", flush=True)
    ds.finalize()
    video_psnr = psnr_of_first_episode(root, demos / "episodes" / f"ep_{episodes[0]['episode']:04d}.npz")
    with open(root / "meta" / "episodes_language.jsonl", "w") as f:
        for row in language:
            f.write(json.dumps(row) + "\n")
    summary = {"repo_id": args.repo_id, "root": str(root), "robot_type": pins.ROBOT_TYPE, "fps": pins.FPS,
               "episodes": len(episodes), "frames": int(sum(r["steps"] for r in episodes)),
               "goals": {g: sum(r["goal"] == g for r in episodes) for g in nv.SO101_GOALS},
               "source_demos": str(demos), "skipped_failures": len(meta["episodes"]) - len(episodes)
               if not args.max_episodes else None,
               "cube_from_obs_max_error_m": max(cube_check), "video_psnr_db_episode_0": video_psnr,
               "seconds": round(time.time() - t, 1),
               "episodes_map": sources}
    (root / "meta" / "conversion.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[convert] {summary['episodes']} episodes, {summary['frames']} frames -> {root} "
          f"(cube check max error {summary['cube_from_obs_max_error_m'] * 1000:.1f} mm)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
