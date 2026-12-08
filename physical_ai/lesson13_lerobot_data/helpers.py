"""Lesson 13 helpers (ours): a synthetic SO-101 dataset in the LeRobot v3.0 layout, its contract, the mutations
for the contract tests, the places of the downloaded datasets, and the figures. No task lives here.

Environment: pixi environment "pai" (pyarrow 26, NumPy). No LeRobot: the lesson reads the files with pyarrow.

The synthetic dataset has an origin: a scripted pick-and-place in joint space. Minimum-jerk moves join seven
way-points (home, above the vial, grasp, close, lift, above the rack, open). The measured state follows the action
with a first-order lag and a small noise. Units as in the course datasets: degrees for the five arm joints and
0 to 100 for the gripper.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physical_ai import course

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos",
          "gripper.pos"]
SIM_CAMERAS = ["observation.images.ego", "observation.images.external_D455"]
TASK_SIM = "Pick up the vial and place it in the rack"           # the task string of the simulated demonstrations
TASK_REAL = "Pick up the vial and place it in the yellow rack"   # the instruction of the real runs (S2R 11 to 14)

# The contract of the simulated SO-101 vial task, as the course datasets state it (meta/info.json, tasks.parquet).
SO101_CONTRACT = {
    "fps": 30,
    "robot_type": "so101_follower",
    "joints": JOINTS,
    "dtype": "float32",
    "cameras": SIM_CAMERAS,
    "camera_shape": [480, 640, 3],
    "tasks": [TASK_SIM],
    "timestamp_tolerance_s": 1e-4,
}

# The five course datasets of S2R "Datasets and Models" and S2R 04, plus real_2 (the 5 real episodes of
# sim_and_real) and lerobot/pusht. Open: in $IMV_DATA. Private: no license tag, in the private copy (fetch.py).
COURSE = ["rack_left", "sim_and_real", "real_50", "augment_02", "cosmos_70"]
PRIVATE = {"rack_left", "sim_and_real"}

# Way-points of the scripted demonstration: degrees for the arm, 0 to 100 for the gripper (open 30, closed 2).
WAYPOINTS = np.array([
    [0.0, -90.0, 90.0, 40.0, -60.0, 30.0],     # home
    [-20.0, -40.0, 60.0, 50.0, -60.0, 30.0],   # above the vial
    [-20.0, -25.0, 55.0, 60.0, -60.0, 30.0],   # down to the vial
    [-20.0, -25.0, 55.0, 60.0, -60.0, 2.0],    # close
    [-20.0, -45.0, 60.0, 40.0, -60.0, 2.0],    # lift
    [25.0, -40.0, 55.0, 45.0, -30.0, 2.0],     # above the rack
    [25.0, -40.0, 55.0, 45.0, -30.0, 30.0],    # open
])


# ----------------------------------------------------------------------------------------------- places
def private_root() -> pathlib.Path:
    """$PAI_PRIVATE_DATA, else the private copy third_party/_web/physical_ai_data (git-ignored)."""
    env = os.environ.get("PAI_PRIVATE_DATA")
    return pathlib.Path(env).expanduser() if env else course.REPO / "third_party" / "_web" / "physical_ai_data"


def dataset_dir(name: str) -> pathlib.Path:
    """The folder of a downloaded dataset (check.py fetch --lesson 13)."""
    if name in PRIVATE:
        return private_root() / "lesson13" / name
    return course.data_dir(13) / name


# ----------------------------------------------------------------------------------------------- synthetic data
def min_jerk(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    return a + (b - a) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def scripted_episode(rng: np.random.Generator, fps: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """One demonstration: (action, state), each of shape (T, 6), float32."""
    points = WAYPOINTS + np.r_[rng.normal(0.0, 4.0, 5), 0.0] * (np.arange(len(WAYPOINTS)) > 0)[:, None]
    parts = [min_jerk(points[i], points[i + 1], int(fps * rng.uniform(0.8, 1.6))) for i in range(len(points) - 1)]
    action = np.vstack(parts + [points[-1][None, :]])
    state = np.empty_like(action)
    state[0] = action[0]
    for t in range(1, len(action)):                   # the servo follows its target with a lag
        state[t] = state[t - 1] + 0.35 * (action[t - 1] - state[t - 1])
    state += rng.normal(0.0, 0.05, state.shape)
    return action.astype(np.float32), state.astype(np.float32)


def vector_array(rows: np.ndarray, dtype=pa.float32()) -> pa.Array:
    rows = np.asarray(rows)
    return pa.FixedSizeListArray.from_arrays(pa.array(rows.reshape(-1), type=dtype), rows.shape[1])


def feature_block(cameras=SIM_CAMERAS, joints=JOINTS, dtype: str = "float32", fps: int = 30) -> dict:
    features = {
        "observation.state": {"dtype": dtype, "fps": fps, "shape": [len(joints)], "names": list(joints)},
        "action": {"dtype": dtype, "fps": fps, "shape": [len(joints)], "names": list(joints)},
    }
    for cam in cameras:
        features[cam] = {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"],
                         "info": {"video.fps": fps, "video.codec": "av1"}}
    for key, kind in (("timestamp", "float32"), ("frame_index", "int64"), ("episode_index", "int64"),
                      ("index", "int64"), ("task_index", "int64")):
        features[key] = {"dtype": kind, "shape": [1], "names": None}
    return features


def make_dataset(root, *, episodes: int = 6, per_file: int = 4, fps: int = 30, seed: int = 0,
                 task: str = TASK_SIM) -> pathlib.Path:
    """Write a synthetic dataset in the LeRobot v3.0 layout: several episodes in each data file, one episode table.

    Returns the root. meta/stats.json holds min, max, mean, std (population) and count of state and action.
    """
    root = pathlib.Path(root)
    rng = np.random.default_rng(seed)
    eps = [scripted_episode(rng, fps) for _ in range(episodes)]
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    rows, index = [], 0
    for e, (action, state) in enumerate(eps):
        n = len(action)
        rows.append({"episode_index": e, "length": n, "from": index, "to": index + n, "file": e // per_file})
        index += n
    for f in sorted({r["file"] for r in rows}):
        members = [r for r in rows if r["file"] == f]
        action = np.vstack([eps[r["episode_index"]][0] for r in members])
        state = np.vstack([eps[r["episode_index"]][1] for r in members])
        frame = np.concatenate([np.arange(r["length"]) for r in members])
        table = pa.table({
            "observation.state": vector_array(state), "action": vector_array(action),
            "timestamp": pa.array((frame / fps).astype(np.float32)),
            "frame_index": pa.array(frame.astype(np.int64)),
            "episode_index": pa.array(np.concatenate([[r["episode_index"]] * r["length"] for r in members])
                                      .astype(np.int64)),
            "index": pa.array(np.arange(members[0]["from"], members[-1]["to"], dtype=np.int64)),
            "task_index": pa.array(np.zeros(len(frame), dtype=np.int64)),
        })
        pq.write_table(table, root / "data" / "chunk-000" / f"file-{f:03d}.parquet")
    pq.write_table(pa.table({
        "episode_index": pa.array([r["episode_index"] for r in rows], pa.int64()),
        "tasks": pa.array([[task]] * len(rows), pa.list_(pa.string())),
        "length": pa.array([r["length"] for r in rows], pa.int64()),
        "data/chunk_index": pa.array([0] * len(rows), pa.int64()),
        "data/file_index": pa.array([r["file"] for r in rows], pa.int64()),
        "dataset_from_index": pa.array([r["from"] for r in rows], pa.int64()),
        "dataset_to_index": pa.array([r["to"] for r in rows], pa.int64()),
    }), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table({"task_index": pa.array([0], pa.int64()), "__index_level_0__": pa.array([task])}),
                   root / "meta" / "tasks.parquet")
    info = {"codebase_version": "v3.0", "robot_type": "so101_follower", "total_episodes": episodes,
            "total_frames": index, "total_tasks": 1, "chunks_size": 1000, "fps": fps,
            "splits": {"train": f"0:{episodes}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": feature_block(fps=fps)}
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    all_state = np.vstack([s for _, s in eps]).astype(np.float64)
    all_action = np.vstack([a for a, _ in eps]).astype(np.float64)
    stats = {k: {"min": v.min(0).tolist(), "max": v.max(0).tolist(), "mean": v.mean(0).tolist(),
                 "std": v.std(0).tolist(), "count": [len(v)]}
             for k, v in (("observation.state", all_state), ("action", all_action))}
    (root / "meta" / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return root


MUTATIONS = ["camera", "joint", "fps", "timestamp", "dtype", "task"]


def mutate(src, dst, kind: str) -> pathlib.Path:
    """Copy a dataset and break one rule of the contract. kind is one of MUTATIONS."""
    src, dst = pathlib.Path(src), pathlib.Path(dst)
    shutil.copytree(src, dst)
    info_path = dst / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    data_files = sorted((dst / "data").rglob("*.parquet"))
    if kind == "camera":                          # a real camera name where the sim name belongs
        info["features"]["observation.images.wrist"] = info["features"].pop("observation.images.ego")
    elif kind == "joint":                         # the gripper column without its unit suffix
        for key in ("observation.state", "action"):
            info["features"][key]["names"][-1] = "gripper"
    elif kind == "fps":
        info["fps"] = 25
    elif kind == "timestamp":                     # episode 1 lost its first frame: time starts at one frame
        for f in data_files:
            t = pq.read_table(f)
            ep = t.column("episode_index").to_numpy()
            ts = t.column("timestamp").to_numpy().copy()
            ts[ep == 1] += np.float32(1.0 / info["fps"])
            pq.write_table(t.set_column(t.schema.get_field_index("timestamp"), "timestamp", pa.array(ts)), f)
    elif kind == "dtype":                         # the state stored as float64
        info["features"]["observation.state"]["dtype"] = "float64"
        for f in data_files:
            t = pq.read_table(f)
            state = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float64)
            i = t.schema.get_field_index("observation.state")
            pq.write_table(t.set_column(i, "observation.state", vector_array(state, pa.float64())), f)
    elif kind == "task":                          # the words of the real runs
        pq.write_table(pa.table({"task_index": pa.array([0], pa.int64()),
                                 "__index_level_0__": pa.array([TASK_REAL])}), dst / "meta" / "tasks.parquet")
    else:
        raise ValueError(f"unknown mutation {kind!r}")
    info_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return dst


# ----------------------------------------------------------------------------------------------- figures
def plot_diff_table(rows: list[list[str]], header: list[str], path, title: str, bad: list[list[bool]]) -> None:
    """A table image: one row for each dataset, red cells where the dataset breaks the contract."""
    from physical_ai.common import plots
    fig, ax = plots.figure(10.5, 0.5 + 0.42 * (len(rows) + 1))
    ax.axis("off")
    colors = [[plots.BAD if b else plots.OK for b in row] for row in bad]
    table = ax.table(cellText=rows, colLabels=header, cellColours=colors, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 1.35)
    for (r, _c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor(plots.NONE)
            cell.set_text_props(weight="bold")
    ax.set_title(title, fontsize=10)
    plots.save(fig, path)
