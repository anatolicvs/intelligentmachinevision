"""Poses stage: camera poses and intrinsics of every frame, written as cameras.json.

cameras.json (schema imv.cameras.v1) holds a frame list after SpAItial's cameras.json, with other key names:
frames[i] = {image, width, height, fx, fy, cx, cy, camera_from_world (4 x 4, OpenCV camera axes)}.
cx, cy follow the OpenCV pixel-centre rule: the centre of the top-left pixel is (0, 0) (core/frames.py).
`world` names the world axes: "y_up" (ARKit with gravity alignment, metres), "z_up" (written by the metric
stage) or "unknown" (a reconstruction frame with free scale and turn, for example VGGT or COLMAP).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core.bundle import SceneBundle

SCHEMA = "imv.cameras.v1"


def write_cameras(path: Path, cap: C.Capture, camera_from_world: np.ndarray, world: str, metric: bool,
                  source: str, extra: dict | None = None, index=None, K_override=None) -> None:
    """index: capture frame of each pose (default: all frames in order). K_override: (n, 3, 3) estimated K."""
    frames = []
    index = list(range(cap.n)) if index is None else list(index)
    for k, i in enumerate(index):
        K = cap.K[i] if K_override is None else K_override[k]
        frames.append({"image": cap.image_paths[i].name, "width": cap.width, "height": cap.height,
                       "fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
                       "camera_from_world": np.asarray(camera_from_world[k]).tolist()})
    path.write_text(json.dumps({"schema": SCHEMA, "world": world, "metric": metric, "source": source,
                                "frames": frames, **(extra or {})}, indent=1) + "\n")


def read_cameras(path: Path) -> dict:
    data = json.loads(Path(path).read_text())
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {data.get('schema')!r}, expected {SCHEMA!r}")
    data["T_cw"] = np.array([f["camera_from_world"] for f in data["frames"]], float)
    # Index of each listed frame in the capture (Image_000001.jpg is 0). A poses plugin may drop frames.
    data["index"] = np.array([int(f["image"].split("_")[-1].split(".")[0]) - 1 for f in data["frames"]])
    data["K"] = np.array([[[f["fx"], 0, f["cx"]], [0, f["fy"], f["cy"]], [0, 0, 1]] for f in data["frames"]])
    return data


def arkit(scene: Path, out: Path, params: dict) -> dict:
    """Use the ARKit trajectory of the capture as it is: metric, gravity-aligned (+Y up)."""
    cap = C.read(SceneBundle(scene).capture_dir)
    if cap.camera_from_world is None:
        raise ValueError("the capture has no cameras/camera_trajectory.json; choose another poses plugin")
    write_cameras(Path(out) / "cameras.json", cap, cap.camera_from_world, world="y_up", metric=True, source="arkit")
    c = cap.world_from_camera()[:, :3, 3]
    return {"frames": cap.n, "path_length_m": float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())}
