"""Lesson 13, the SO-101 data contract: our reference solution.

Tasks in our words (sources: README.md of this folder):
  Ex 1   The v3.0 layout: read the index of episodes, the tasks and the data files; split the dataset into one
         file for each episode (the v2.1 layout that the GR00T conversion of S2R 10 asks for).
  Ex 2   The contract: recompute the statistics, and check a dataset against a written contract.
  Ex 3   The schema diff: compare two datasets, rename cameras, and follow each camera from training to
         evaluation.
  Extension  Trajectory hashes: which augmented episodes repeat a trajectory.

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
pyarrow loads inside the functions, so `check.py show` can print this file in any environment.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np


# ---------------------------------------------------------------- Ex 1: the v3.0 layout
def read_v3(root) -> dict:
    """Ex 1: a LeRobot v3.0 dataset as {"info", "tasks", "episodes", "data"}.

    tasks     {task_index: task string}; tasks.parquet keeps the string in the column "__index_level_0__"
    episodes  one dict for each episode, sorted: episode_index, length, from, to, chunk, file, tasks
    data      every data file data/chunk-*/file-*.parquet as one table, in (chunk, file) order. The global index
              (dataset_from_index) finds an episode; the file numbers of the index can be stale (see validate).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = pathlib.Path(root)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    t = pq.read_table(root / "meta" / "tasks.parquet")
    text = "task" if "task" in t.column_names else "__index_level_0__"
    tasks = dict(zip(t.column("task_index").to_pylist(), t.column(text).to_pylist()))
    columns = ["episode_index", "length", "dataset_from_index", "dataset_to_index", "data/chunk_index",
               "data/file_index", "tasks"]
    meta = pa.concat_tables([pq.read_table(f, columns=columns)
                             for f in sorted((root / "meta" / "episodes").rglob("*.parquet"))])
    episodes = sorted(({"episode_index": r["episode_index"], "length": r["length"],
                        "from": r["dataset_from_index"], "to": r["dataset_to_index"],
                        "chunk": r["data/chunk_index"], "file": r["data/file_index"], "tasks": r["tasks"]}
                       for r in meta.to_pylist()), key=lambda e: e["episode_index"])
    data = pa.concat_tables([pq.read_table(f) for f in sorted((root / "data").glob("chunk-*/file-*.parquet"))])
    return {"info": info, "tasks": tasks, "episodes": episodes, "data": data}


def episode_table(dataset: dict, episode_index: int) -> pa.Table:
    """Ex 1: the rows of one episode: the global index from dataset_from_index up to dataset_to_index."""
    e = next(e for e in dataset["episodes"] if e["episode_index"] == episode_index)
    first = dataset["data"].column("index")[0].as_py()
    return dataset["data"].slice(e["from"] - first, e["to"] - e["from"])


def split_v21(root, out) -> list[pathlib.Path]:
    """Ex 1: write the v2.1 layout: one parquet file for each episode, meta/episodes.jsonl, meta/tasks.jsonl and
    meta/info.json with codebase_version "v2.1". Returns the episode files in episode order.
    """
    import pyarrow.parquet as pq

    ds = read_v3(root)
    out = pathlib.Path(out)
    size = ds["info"].get("chunks_size", 1000)
    files = []
    for e in ds["episodes"]:
        i = e["episode_index"]
        path = out / "data" / f"chunk-{i // size:03d}" / f"episode_{i:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(episode_table(ds, i), path)
        files.append(path)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    info = dict(ds["info"], codebase_version="v2.1", total_chunks=(len(ds["episodes"]) - 1) // size + 1,
                data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    with open(out / "meta" / "episodes.jsonl", "w", encoding="utf-8") as fh:
        for e in ds["episodes"]:
            fh.write(json.dumps({"episode_index": e["episode_index"], "tasks": e["tasks"], "length": e["length"]})
                     + "\n")
    with open(out / "meta" / "tasks.jsonl", "w", encoding="utf-8") as fh:
        for index, task in sorted(ds["tasks"].items()):
            fh.write(json.dumps({"task_index": index, "task": task}) + "\n")
    return files


# ---------------------------------------------------------------- Ex 2: the contract
def recompute_stats(table: pa.Table, keys) -> dict:
    """Ex 2: {key: {"min", "max", "mean", "std", "count"}} over all rows. std is the population value (ddof 0)."""
    out = {}
    for key in keys:
        x = np.stack(table.column(key).to_numpy(zero_copy_only=False)).astype(np.float64)
        out[key] = {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(),
                    "std": x.std(0).tolist(), "count": [int(len(x))]}
    return out


def validate(root, contract: dict) -> list[str]:
    """Ex 2: the broken rules of a dataset, as messages that start with the rule:

    "fps: ...", "robot_type: ...", "camera: ...", "joint: ...", "dtype: ...", "timestamp: ...", "episodes: ...",
    "task: ...". An empty list means: the dataset keeps the contract. Timestamps follow the fps of the contract.
    """
    import pyarrow as pa

    ds = read_v3(root)
    info, data, problems = ds["info"], ds["data"], []
    if info["fps"] != contract["fps"]:
        problems.append(f"fps: {info['fps']} instead of {contract['fps']}")
    if info.get("robot_type") != contract["robot_type"]:
        problems.append(f"robot_type: {info.get('robot_type')!r} instead of {contract['robot_type']!r}")
    cams = sorted(k for k, v in info["features"].items() if v["dtype"] in ("video", "image"))
    if cams != sorted(contract["cameras"]):
        problems.append(f"camera: {cams} instead of {sorted(contract['cameras'])}")
    for key in ("observation.state", "action"):
        feature = info["features"][key]
        if feature.get("names") != contract["joints"]:
            problems.append(f"joint: {key} names {feature.get('names')}")
        stored = data.schema.field(key).type.value_type
        if feature["dtype"] != contract["dtype"] or stored != pa.from_numpy_dtype(np.dtype(contract["dtype"])):
            problems.append(f"dtype: {key} is {feature['dtype']} in info.json and {stored} in the data")
    frame = data.column("frame_index").to_numpy()
    stamp = data.column("timestamp").to_numpy().astype(np.float64)
    error = np.abs(stamp - frame / contract["fps"])
    if error.max() > contract["timestamp_tolerance_s"]:
        bad = sorted(set(data.column("episode_index").to_numpy()[error > contract["timestamp_tolerance_s"]]))
        problems.append(f"timestamp: off by up to {error.max():.4f} s in episodes {bad[:5]}")
    lengths = sum(e["length"] for e in ds["episodes"])
    if lengths != data.num_rows or info["total_frames"] != data.num_rows or \
            info["total_episodes"] != len(ds["episodes"]):
        problems.append(f"episodes: {len(ds['episodes'])} episodes, {lengths} frames in the index, "
                        f"{data.num_rows} rows, info says {info['total_episodes']} and {info['total_frames']}")
    first = data.column("index")[0].as_py()
    labels = data.column("episode_index").to_numpy()
    wrong = [e["episode_index"] for e in ds["episodes"]
             if e["to"] - e["from"] != e["length"] or not np.all(labels[e["from"] - first:e["to"] - first]
                                                                 == e["episode_index"])]
    if wrong:
        problems.append(f"episodes: {len(wrong)} episodes have an index range that does not hold their rows, "
                        f"for example episode {wrong[0]}")
    named = sorted({(e["chunk"], e["file"]) for e in ds["episodes"]})
    missing = [cf for cf in named if not (pathlib.Path(root) / info["data_path"].format(
        chunk_index=cf[0], file_index=cf[1])).is_file()]
    if missing:
        problems.append(f"episodes: the index names {len(missing)} data files that do not exist, "
                        f"for example chunk {missing[0][0]} file {missing[0][1]}")
    extra = sorted(set(ds["tasks"].values()) - set(contract["tasks"]))
    if extra:
        problems.append(f"task: unknown task strings {extra}")
    return problems


# ---------------------------------------------------------------- Ex 3: the schema diff
def summary(dataset: dict) -> dict:
    """Ex 3: the facts of a dataset that two datasets must share to train one policy."""
    info = dataset["info"]
    return {
        "robot_type": info.get("robot_type"),
        "fps": info["fps"],
        "cameras": sorted(k for k, v in info["features"].items() if v["dtype"] in ("video", "image")),
        "joints": list(info["features"]["observation.state"].get("names") or []),
        "dtype": info["features"]["observation.state"]["dtype"],
        "tasks": sorted(set(dataset["tasks"].values())),
        "episodes": len(dataset["episodes"]),
        "frames": dataset["data"].num_rows,
    }


def schema_diff(a: dict, b: dict) -> dict:
    """Ex 3: {field: (value in a, value in b)} for each field of summary() that differs, without the counts."""
    sa, sb = summary(a), summary(b)
    return {k: (sa[k], sb[k]) for k in sa if k not in ("episodes", "frames") and sa[k] != sb[k]}


def rename_cameras(info: dict, mapping: dict) -> dict:
    """Ex 3: a copy of info.json in which each camera observation.images.OLD becomes observation.images.NEW."""
    features = {}
    for key, value in info["features"].items():
        short = key.removeprefix("observation.images.")
        new = f"observation.images.{mapping[short]}" if key.startswith("observation.images.") and short in mapping \
            else key
        features[new] = value
    return dict(info, features=features)


def camera_feeds(modality: dict, rename: dict) -> dict:
    """Ex 3: which camera feeds each input of the policy, in training and in evaluation.

    modality  input of the policy -> camera key of the dataset (the modality file of training)
    rename    camera key of the environment -> input of the policy (the rename map of evaluation)
    In simulation the dataset and the environment use the same camera keys. Returns
    {input: (camera in training, camera in evaluation)}.
    """
    evaluation = {policy: camera for camera, policy in rename.items()}
    return {policy: (camera, evaluation.get(policy)) for policy, camera in sorted(modality.items())}


# ---------------------------------------------------------------- Extension: trajectory hashes
def trajectory_hash(actions: np.ndarray) -> str:
    """Extension: a fingerprint of an action trajectory: SHA-256 of its float32 bytes (shape included)."""
    a = np.ascontiguousarray(actions, dtype=np.float32)
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def distinct_trajectories(dataset: dict) -> dict:
    """Extension: {hash: [episode indices]} over the action columns of all episodes.

    The rows of an episode come from the column episode_index, not from the index ranges: Ex 2 found index ranges
    that do not hold their rows.
    """
    labels = dataset["data"].column("episode_index").to_numpy()
    actions = np.stack(dataset["data"].column("action").to_numpy(zero_copy_only=False))
    out: dict[str, list[int]] = {}
    for i in np.unique(labels):
        out.setdefault(trajectory_hash(actions[labels == i]), []).append(int(i))
    return out
