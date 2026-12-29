"""Readers for InternData-N1 trajectories (ours).

InternData-N1 (InternRobotics, CC BY-NC-SA 4.0) stores each scene in the LeRobot v2.1 layout:
meta/info.json, meta/episodes.jsonl, data/chunk-000/episode_NNNNNN.parquet and images or videos.
This module reads two of its subsets without the InternNav package.

VLN-CE R2R (discrete actions)
    One parquet row per frame. Column `action` holds the action that LED TO the frame: -1 in frame 0.
    InternNav shifts it by one and appends STOP (internnav/dataset/internvla_n1_lerobot_dataset.py, line 861:
    `actions = item['actions'][1:] + [0]`). `next_actions()` does the same.
    Codes (same file, line 950): 0 STOP, 1 FORWARD, 2 TURN LEFT, 3 TURN RIGHT.
    Five camera settings per episode, for example `125cm_0deg` (height 1.25 m, pitch 0 degrees).
    Images: videos/chunk-000/observation.images.rgb.<setting>/episode_NNNNNN_<frame>.jpg (640 x 480)
    and observation.images.depth.<setting>/..._<frame>.png (int32, millimetres).

VLN-N1 (continuous poses)
    One parquet row per frame: `observation.camera_intrinsic` (3 x 3), `observation.camera_extrinsic` (4 x 4)
    and `action` (4 x 4 world pose of the frame). RGB and depth come as MP4 videos (480 x 272, 10 fps).
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass, field

import numpy as np

ACTIONS = ("STOP", "FORWARD", "LEFT", "RIGHT")
FORWARD_M = 0.25  # VLN-CE step length (Krantz et al. 2020)
TURN_DEG = 15.0  # VLN-CE turn angle
SETTINGS = ("125cm_0deg", "125cm_30deg", "125cm_45deg", "60cm_15deg", "60cm_30deg")


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def next_actions(stored) -> np.ndarray:
    """Labels for frames 0..T-1: the action taken AT each frame. Drop the leading -1, append STOP (0)."""
    a = np.asarray(stored, dtype=np.int64).reshape(-1)
    if a.size == 0:
        return a
    return np.concatenate([a[1:], [0]])


def yaw_and_xy(pose, forward_sign: float = 1.0) -> tuple[float, np.ndarray]:
    """Heading angle (rad) and ground position of a 4 x 4 camera-to-world pose. World z points up.

    VLN-CE poses use a camera with x right, y down, z forward: forward_sign = +1 (the third column).
    VLN-N1 poses use the OpenGL camera, x right, y up, z backward: forward_sign = -1.
    test_data.py checks both signs against the direction of travel.
    """
    p = np.asarray(pose, dtype=np.float64).reshape(4, 4)
    fwd = forward_sign * p[:3, 2]
    return math.atan2(fwd[1], fwd[0]), p[:2, 3].copy()


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass
class CEEpisode:
    scene: str
    index: int
    instruction: str
    actions: np.ndarray  # (T,) next action of each frame
    poses: np.ndarray  # (T, 4, 4) for the chosen setting
    root: pathlib.Path = field(repr=False)
    setting: str = "125cm_0deg"

    @property
    def length(self) -> int:
        return int(self.actions.size)

    def rgb_path(self, frame: int, setting: str | None = None) -> pathlib.Path:
        s = setting or self.setting
        return self.root / "videos" / "chunk-000" / f"observation.images.rgb.{s}" / f"episode_{self.index:06d}_{frame}.jpg"

    def depth_path(self, frame: int, setting: str | None = None) -> pathlib.Path:
        s = setting or self.setting
        return self.root / "videos" / "chunk-000" / f"observation.images.depth.{s}" / f"episode_{self.index:06d}_{frame}.png"


def load_ce_scene(root, setting: str = "125cm_0deg") -> list[CEEpisode]:
    """All episodes of one VLN-CE scene folder (one entry for each instruction of an episode)."""
    import pandas as pd

    root = pathlib.Path(root)
    out = []
    for ep in read_jsonl(root / "meta" / "episodes.jsonl"):
        i = int(ep["episode_index"])
        df = pd.read_parquet(root / "data" / f"chunk-{i // 1000:03d}" / f"episode_{i:06d}.parquet")
        if len(df) != int(ep["length"]):
            raise ValueError(f"{root.name} episode {i}: {len(df)} rows, meta says {ep['length']}")
        poses = np.stack([np.stack(p) for p in df[f"pose.{setting}"]]).astype(np.float32)
        acts = next_actions(df["action"].to_numpy())
        for text in str(ep["tasks"][0]).split("<INSTRUCTION_SEP>"):
            out.append(CEEpisode(root.name, i, text.strip(), acts, poses, root, setting))
    return out


def ce_scenes(base) -> list[pathlib.Path]:
    base = pathlib.Path(base)
    return sorted(p for p in base.iterdir() if (p / "meta" / "episodes.jsonl").exists())


def step_motion(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance and signed heading change between consecutive poses: (T-1,), (T-1,) in metres and degrees."""
    dist, turn = [], []
    for a, b in zip(poses[:-1], poses[1:]):
        ya, pa = yaw_and_xy(a)
        yb, pb = yaw_and_xy(b)
        dist.append(float(np.linalg.norm(pb - pa)))
        turn.append(math.degrees(wrap(yb - ya)))
    return np.array(dist), np.array(turn)


# ---------------------------------------------------------------- VLN-N1


@dataclass
class N1Episode:
    scene: str
    index: int
    instruction: str
    poses: np.ndarray  # (T, 4, 4) world pose of each frame (column `action`)
    intrinsic: np.ndarray  # (3, 3)
    root: pathlib.Path = field(repr=False)

    @property
    def length(self) -> int:
        return int(self.poses.shape[0])

    def video_path(self, kind: str = "rgb") -> pathlib.Path:
        return self.root / "videos" / "chunk-000" / f"observation.video.{kind}" / f"episode_{self.index:06d}.mp4"


def n1_instruction(tasks) -> str:
    """The whole-episode instruction of a VLN-N1 episode: `sum_instruction` if present, else the sub-instructions."""
    for t in tasks:
        if isinstance(t, dict) and t.get("sum_instruction"):
            return str(t["sum_instruction"])
    return " ".join(str(t.get("sub_instruction", "")) for t in tasks if isinstance(t, dict)).strip()


def load_n1_scene(root) -> list[N1Episode]:
    import pandas as pd

    root = pathlib.Path(root)
    out = []
    for ep in read_jsonl(root / "meta" / "episodes.jsonl"):
        i = int(ep["episode_index"])
        path = root / "data" / f"chunk-{i // 1000:03d}" / f"episode_{i:06d}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        poses = np.stack([np.asarray(a, dtype=np.float32).reshape(4, 4) for a in df["action"]])
        k = np.asarray(df["observation.camera_intrinsic"].iloc[0], dtype=np.float32).reshape(3, 3)
        out.append(N1Episode(root.name, i, n1_instruction(ep["tasks"]), poses, k, root))
    return out


N1_FORWARD = -1.0  # VLN-N1 camera convention (OpenGL)


def future_waypoints(poses: np.ndarray, t: int, horizon: int = 8, stride: int = 3, forward_sign: float = N1_FORWARD) -> np.ndarray:
    """Positions of frames t + stride, ..., t + horizon * stride in the ground frame of frame t: (horizon, 2).

    x = forward, y = left, metres. Frames past the end repeat the last pose (the robot stands still).
    The heading comes from the camera forward axis projected on the ground plane (world z is up).
    """
    yaw, origin = yaw_and_xy(poses[t], forward_sign)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, s], [-s, c]])  # world -> robot ground frame
    idx = np.minimum(t + stride * np.arange(1, horizon + 1), poses.shape[0] - 1)
    xy = np.stack([poses[j][:2, 3].astype(np.float64) for j in idx])
    return (rot @ (xy - origin).T).T.astype(np.float32)
