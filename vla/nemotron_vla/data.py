"""Demonstration files, feature files, digests and normalization of the Nemotron-VLA lesson (ours).

A demonstration file (`demos.npz`) holds, for N steps:
  images_<camera>  uint8 (N, 224, 224, 3)     one array for each camera
  states           float32 (N, S)             robot state of the policy
  actions          float32 (N, A)             expert action
  episode, step    int32 (N,)
  instruction_id   int32 (N,)                 index into meta["instructions"]
  meta             JSON string: instructions, cameras, episode records, seeds, source
A feature file (`features.npz`) holds the RADIO summary of each image and the Nemotron vector of each instruction.

`digest` hashes the array contents, not the file bytes, so a repeated run can be compared array by array.
This module needs only NumPy, so both environments (lesson and Playground) can import it.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np


def digest(arrays: dict[str, np.ndarray]) -> str:
    """SHA-256 over the sorted keys, dtypes, shapes and bytes of the arrays."""
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.ascontiguousarray(arrays[key])
        h.update(f"{key}|{a.dtype.str}|{a.shape}\n".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save(path: pathlib.Path, arrays: dict[str, np.ndarray], meta: dict) -> str:
    """Write arrays and meta (JSON) to `path`; return the digest of the arrays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    d = digest(arrays)
    meta = dict(meta, digest=d)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    tmp.replace(path)
    return d


def load(path: pathlib.Path) -> tuple[dict[str, np.ndarray], dict]:
    """Read a file of `save`. Check the digest."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    if meta.get("digest") != digest(arrays):
        raise ValueError(f"{path}: the arrays do not match their digest")
    return arrays, meta


def cameras(arrays: dict[str, np.ndarray]) -> list[str]:
    return sorted(k[len("images_"):] for k in arrays if k.startswith("images_"))


def stats(x: np.ndarray, floor: float = 1e-3) -> dict[str, list[float]]:
    """Mean and standard deviation for each column. The floor keeps a constant column finite."""
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), floor)
    return {"mean": mean.astype(np.float32).tolist(), "std": std.astype(np.float32).tolist()}


def normalize(x: np.ndarray, s: dict | None) -> np.ndarray:
    if s is None:
        return x.astype(np.float32)
    return ((x - np.asarray(s["mean"], np.float32)) / np.asarray(s["std"], np.float32)).astype(np.float32)


def denormalize(x: np.ndarray, s: dict | None) -> np.ndarray:
    if s is None:
        return x.astype(np.float32)
    return (x * np.asarray(s["std"], np.float32) + np.asarray(s["mean"], np.float32)).astype(np.float32)


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a success rate."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def vision_input(features: dict[str, np.ndarray], cams: list[str]) -> np.ndarray:
    """The vision vector of the policy: the RADIO summaries of the cameras, one after the other."""
    return np.concatenate([features[f"radio_{c}"] for c in cams], axis=1).astype(np.float32)


def episode_plan(base_seed: int, per_goal: int, goals: list[str]) -> list[tuple[int, str, int]]:
    """(index, goal, seed): the goals alternate, and episode i uses seed base_seed + i."""
    plan = []
    for e in range(per_goal):
        for g in goals:
            i = len(plan)
            plan.append((i, g, base_seed + i))
    return plan
