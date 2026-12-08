"""Stage 6: export. Write one robot episode as a small dataset in the LeRobot layout.

Upstream records rollouts of the trained policy and writes them with robotic_grounding/scripts/export_lerobot.py
(layout "v3.0": one parquet file for the frames, one for the episodes, three small files of metadata). This
file writes the same layout for one episode of the gripper. It writes no camera video.

Each row is one control step:

    observation.state   13 numbers: 6 joint positions of the gripper, 3 position of the box, 4 quaternion (w x y z)
    action               6 numbers: the joint targets that the robot got in that step
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

STATE_NAMES = ["gx", "gy", "gz", "gyaw", "pad_l", "pad_r", "box_x", "box_y", "box_z", "box_qw", "box_qx", "box_qy", "box_qz"]
ACTION_NAMES = ["gx", "gy", "gz", "gyaw", "pad_l", "pad_r"]


def _stats(values: np.ndarray) -> dict:
    return {"min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist(),
            "mean": values.mean(axis=0).tolist(), "std": values.std(axis=0).tolist(), "count": [len(values)]}


def write_episode(rollout: dict, out_dir: Path, fps: int = 20, task: str = "pick up the box and put it down 15 cm to the left",
                  robot_type: str = "two_pad_gripper") -> dict:
    """Write one rollout of ground.RobotSim.rollout as a dataset. Returns the content of meta/info.json."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir = Path(out_dir)
    state = np.hstack((rollout["gripper_q"], rollout["box_pos"], rollout["box_quat"])).astype(np.float32)
    action = np.asarray(rollout["command"], dtype=np.float32)
    steps = len(state)
    data_dir, episode_dir = out_dir / "data" / "chunk-000", out_dir / "meta" / "episodes" / "chunk-000"
    data_dir.mkdir(parents=True, exist_ok=True)
    episode_dir.mkdir(parents=True, exist_ok=True)

    done = np.zeros(steps, dtype=bool)
    done[-1] = True
    table = pa.table({
        "observation.state": pa.array(state.tolist(), type=pa.list_(pa.float32())),
        "action": pa.array(action.tolist(), type=pa.list_(pa.float32())),
        "episode_index": pa.array(np.zeros(steps, dtype=np.int64)),
        "frame_index": pa.array(np.arange(steps, dtype=np.int64)),
        "timestamp": pa.array((np.arange(steps) / fps).astype(np.float32)),
        "next.done": pa.array(done),
        "index": pa.array(np.arange(steps, dtype=np.int64)),
        "task_index": pa.array(np.zeros(steps, dtype=np.int64)),
    })
    pq.write_table(table, data_dir / "file-000.parquet")
    pq.write_table(pa.table({
        "episode_index": pa.array([0], type=pa.int64()), "tasks": pa.array([[task]]), "length": pa.array([steps], type=pa.int64()),
        "data/chunk_index": pa.array([0], type=pa.int64()), "data/file_index": pa.array([0], type=pa.int64()),
        "dataset_from_index": pa.array([0], type=pa.int64()), "dataset_to_index": pa.array([steps], type=pa.int64()),
    }), episode_dir / "file-000.parquet")

    def feature(dtype: str, shape: list[int], names=None) -> dict:
        return {"dtype": dtype, "shape": shape, "names": names, "fps": fps}

    features = {"observation.state": feature("float32", [state.shape[1]], STATE_NAMES),
                "action": feature("float32", [action.shape[1]], ACTION_NAMES)}
    for name in ("episode_index", "frame_index", "timestamp", "next.done", "index", "task_index"):
        features[name] = feature({"next.done": "bool", "timestamp": "float32"}.get(name, "int64"), [1])
    info = {
        "codebase_version": "v3.0", "robot_type": robot_type, "total_episodes": 1, "total_frames": steps,
        "total_tasks": 1, "chunks_size": 1000, "fps": fps, "splits": {"train": "0:1"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "features": features,
    }
    (out_dir / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out_dir / "meta" / "stats.json").write_text(json.dumps(
        {"observation.state": _stats(state), "action": _stats(action)}, indent=2) + "\n")
    (out_dir / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task}) + "\n")
    return info


def read_episode(out_dir: Path) -> dict:
    """Read the dataset back: the metadata and the two arrays."""
    import pyarrow.parquet as pq

    out_dir = Path(out_dir)
    info = json.loads((out_dir / "meta" / "info.json").read_text())
    table = pq.read_table(out_dir / info["data_path"].format(chunk_index=0, file_index=0))
    return {"info": info, "columns": table.column_names, "rows": table.num_rows,
            "state": np.array(table["observation.state"].to_pylist(), dtype=np.float32),
            "action": np.array(table["action"].to_pylist(), dtype=np.float32),
            "timestamp": np.array(table["timestamp"].to_pylist(), dtype=np.float32)}
