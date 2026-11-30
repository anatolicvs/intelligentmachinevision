"""Lesson 13, the SO-101 data contract: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 13
Read README.md of this folder first. The functions match solution.py one to one.
The tests run in the pixi environment "pai" (pyarrow, NumPy). helpers.make_dataset writes a small dataset to try.
"""

from __future__ import annotations

import hashlib  # noqa: F401
import json  # noqa: F401
import pathlib  # noqa: F401

import numpy as np  # noqa: F401

try:                                   # the tests run in the environment pai, which has pyarrow
    import pyarrow as pa  # noqa: F401
    import pyarrow.parquet as pq  # noqa: F401
except ImportError:                    # `check.py status` reads this file in other environments
    pa = pq = None


# ---------------------------------------------------------------- Ex 1: the v3.0 layout
def read_v3(root) -> dict:
    """Ex 1: a LeRobot v3.0 dataset as a dict with four keys.

    "info"      meta/info.json as a dict
    "tasks"     {task_index: task string} from meta/tasks.parquet. The task string sits in a column "task" or,
                as pandas writes it, in the column "__index_level_0__".
    "episodes"  a list of dicts, sorted by episode_index, read from every file meta/episodes/**/*.parquet:
                {"episode_index", "length", "from": dataset_from_index, "to": dataset_to_index,
                 "chunk": data/chunk_index, "file": data/file_index, "tasks": the list of task strings}
    "data"      one pyarrow table: every file data/chunk-*/file-*.parquet, read in (chunk, file) order. Find an
                episode by its global index, not by its file number: a merged dataset can keep stale file numbers.
    """
    raise NotImplementedError("lesson 13, Ex 1: read_v3")


def episode_table(dataset: dict, episode_index: int) -> pa.Table:
    """Ex 1: the rows of one episode of read_v3(): global index from "from" (included) to "to" (excluded).

    The column "index" holds the global index; the first row of dataset["data"] need not have index 0.
    """
    raise NotImplementedError("lesson 13, Ex 1: episode_table")


def split_v21(root, out) -> list[pathlib.Path]:
    """Ex 1: write the v2.1 layout of the dataset at `root` into the folder `out`. Returns the episode files.

    out/data/chunk-CCC/episode_EEEEEE.parquet   one file for each episode (CCC = episode // chunks_size)
    out/meta/episodes.jsonl                     one line {"episode_index", "tasks", "length"} for each episode
    out/meta/tasks.jsonl                        one line {"task_index", "task"} for each task
    out/meta/info.json                          info.json with codebase_version "v2.1" and the v2.1 data_path
    """
    raise NotImplementedError("lesson 13, Ex 1: split_v21")


# ---------------------------------------------------------------- Ex 2: the contract
def recompute_stats(table: pa.Table, keys) -> dict:
    """Ex 2: {key: {"min", "max", "mean", "std", "count"}} of the vector columns `keys` over all rows.

    Each value is a list with one number for each element of the vector; "count" is [number of rows].
    Compute in float64. std is the population standard deviation (divide by n).
    """
    raise NotImplementedError("lesson 13, Ex 2: recompute_stats")


def validate(root, contract: dict) -> list[str]:
    """Ex 2: the broken rules of the dataset at `root`; an empty list if it keeps the contract.

    Each message starts with its rule: "fps: ", "robot_type: ", "camera: ", "joint: ", "dtype: ", "timestamp: ",
    "episodes: " or "task: ". The contract keys are in helpers.SO101_CONTRACT. The rules:
      fps         info fps equals the contract fps
      robot_type  info robot_type equals the contract one
      camera      the set of features with dtype "video" or "image" equals the contract cameras
      joint       the names of observation.state and of action equal the contract joints, in order
      dtype       info.json and the stored arrays of both vectors have the contract dtype
      timestamp   |timestamp - frame_index / contract fps| stays within timestamp_tolerance_s
      episodes    the episode lengths, the data rows and info total_frames, total_episodes agree; each index range
                  [from, to) has `length` rows, all with that episode_index; and each data file that the index
                  names (info["data_path"] with chunk_index and file_index) exists
      task        every task string of the dataset is a contract task
    """
    raise NotImplementedError("lesson 13, Ex 2: validate")


# ---------------------------------------------------------------- Ex 3: the schema diff
def summary(dataset: dict) -> dict:
    """Ex 3: the facts of a read_v3() dataset: {"robot_type", "fps", "cameras" (sorted), "joints" (names of
    observation.state), "dtype" (of observation.state), "tasks" (sorted strings), "episodes", "frames"}.
    """
    raise NotImplementedError("lesson 13, Ex 3: summary")


def schema_diff(a: dict, b: dict) -> dict:
    """Ex 3: {field: (value in a, value in b)} for each field of summary() that differs. Leave out the counts
    "episodes" and "frames": two datasets of different size can still train one policy.
    """
    raise NotImplementedError("lesson 13, Ex 3: schema_diff")


def rename_cameras(info: dict, mapping: dict) -> dict:
    """Ex 3: a copy of info.json where each feature "observation.images.OLD" with OLD in mapping becomes
    "observation.images." + mapping[OLD]. Other features stay. Do not change the argument.
    """
    raise NotImplementedError("lesson 13, Ex 3: rename_cameras")


def camera_feeds(modality: dict, rename: dict) -> dict:
    """Ex 3: which camera feeds each input of the policy in training and in evaluation.

    modality  {policy input: dataset camera key}, the modality file of training
    rename    {environment camera key: policy input}, the rename map of the evaluation command
    In simulation the dataset and the environment use the same camera keys.
    Returns {policy input: (camera in training, camera in evaluation)}, the evaluation camera None if no camera
    feeds that input.
    """
    raise NotImplementedError("lesson 13, Ex 3: camera_feeds")


# ---------------------------------------------------------------- Extension: trajectory hashes
def trajectory_hash(actions: np.ndarray) -> str:
    """Extension: a fingerprint of an action trajectory (T, 6): the SHA-256 hex digest of its shape and of its
    float32 bytes. Two episodes with the same actions get the same hash.
    """
    raise NotImplementedError("lesson 13, Extension: trajectory_hash")


def distinct_trajectories(dataset: dict) -> dict:
    """Extension: {hash: [episode indices]} for the action columns of all episodes of a read_v3() dataset.

    Take the rows of an episode from the column episode_index, not from the index ranges (Ex 2 tells you why).
    """
    raise NotImplementedError("lesson 13, Extension: distinct_trajectories")
