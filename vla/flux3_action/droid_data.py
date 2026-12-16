"""DROID observations in the FLUX 3 Action contract, read from the pinned Cosmos3-DROID sample.

The sample (pins.DATASET_FILES) holds 27 complete episodes in its first data and video files. One window
start s gives the inputs (three 360x640 frames at s, state at s, caption) and the 32 recorded commands
s .. s+31 (flux-action docs/prepare.md, "Training windows"). Starts come from the keep ranges.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from vla.flux3_action import pins

CAMERAS = {  # model camera key -> Cosmos3-DROID stream
    pins.CAMERA_KEYS[0]: "observation.image.wrist_image_left",
    pins.CAMERA_KEYS[1]: "observation.image.exterior_image_1_left",
    pins.CAMERA_KEYS[2]: "observation.image.exterior_image_2_left",
}
FILTER_PREFIX = "gs://xembodiment_data/r2d2/r2d2-data-full/"  # key format of the keep-range file


@dataclass
class Episode:
    index: int
    episode_id: str
    caption: str  # first paraphrase: Cosmos3-DROID joins several with " | "
    length: int
    first_frame: dict[str, int]  # camera key -> frame index of the episode start in its video file
    state: np.ndarray  # (N, 8) float32: 7 joint positions (rad), gripper closed fraction
    action: np.ndarray  # (N, 8) float32: 7 commanded joint positions (rad), gripper command
    keep_ranges: list[tuple[int, int]]

    def starts(self, chunk: int = pins.CHUNK) -> list[int]:
        """Window starts that the keep ranges allow: a range [a, b) allows a .. b - (chunk + 1)."""
        out = []
        for a, b in self.keep_ranges:
            out += list(range(a, min(b, self.length) - chunk))
        return out


def _filter_key(episode_id: str) -> str:
    base = FILTER_PREFIX + episode_id.strip("/")
    return f"{base}/recordings/MP4--{base}/trajectory.h5"


def episodes(root=None) -> list[Episode]:
    """Episodes whose data and three videos all lie in file 000 of chunk 000."""
    import pyarrow.parquet as pq

    root = root or pins.DATA_DIR
    meta = pq.read_table(root / "success/meta/episodes/chunk-000/file-000.parquet").to_pylist()
    data = pq.read_table(root / "success/data/chunk-000/file-000.parquet", columns=[
        "episode_index", "frame_index", "timestamp", "observation.state.joint_positions",
        "observation.state.gripper_position", "action.joint_position", "action.gripper_position"]).to_pydict()
    keep = json.loads((root / pins.FILTER_FILE).read_text())
    ep_col = np.asarray(data["episode_index"])
    out = []
    for row in meta:
        files = [row["data/file_index"], row["data/chunk_index"]]
        files += [row[f"videos/{s}/file_index"] for s in CAMERAS.values()]
        files += [row[f"videos/{s}/chunk_index"] for s in CAMERAS.values()]
        if any(files):
            continue
        n = int(row["length"])
        idx = np.flatnonzero(ep_col == row["episode_index"])
        if idx.size != n or not np.array_equal(np.asarray(data["frame_index"])[idx], np.arange(n)):
            raise ValueError(f"episode {row['episode_index']}: rows are not contiguous")

        def cat(joints: str, gripper: str) -> np.ndarray:
            j = np.asarray([data[joints][i] for i in idx], np.float32)
            g = np.asarray([data[gripper][i] for i in idx], np.float32).reshape(n, 1)
            return np.concatenate([j, g], axis=1)

        first = {}
        for key, stream in CAMERAS.items():
            f0, f1 = (float(row[f"videos/{stream}/{s}"]) * pins.FPS for s in ("from_timestamp", "to_timestamp"))
            if abs(f0 - round(f0)) > 1e-3 or round(f1) - round(f0) != n:
                raise ValueError(f"episode {row['episode_index']}: video bounds of {stream} are off the frame grid")
            first[key] = int(round(f0))
        out.append(Episode(
            index=int(row["episode_index"]), episode_id=row["episode_id"],
            caption=row["tasks"][0].split(" | ")[0], length=n, first_frame=first,
            state=cat("observation.state.joint_positions", "observation.state.gripper_position"),
            action=cat("action.joint_position", "action.gripper_position"),
            keep_ranges=[tuple(r) for r in keep.get(_filter_key(row["episode_id"]), [])],
        ))
    return out


def decode_frames(path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    """Frames by index from the file start (pts / time_base at 15 fps), as uint8 (360, 640, 3) RGB."""
    import av

    wanted = sorted(set(frame_indices))
    out: dict[int, np.ndarray] = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        ticks = 1 / (float(stream.time_base) * pins.FPS)  # pts per frame
        for target in wanted:
            if target in out:
                continue
            container.seek(int(round(target * ticks)), stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                i = int(round(frame.pts / ticks))
                if i in wanted and i not in out:
                    out[i] = frame.to_ndarray(format="rgb24")
                if i >= target:
                    break
    missing = [i for i in wanted if i not in out]
    if missing:
        raise ValueError(f"{path}: frames not decoded: {missing[:5]}")
    return out


def observations(ep: Episode, starts: list[int], root=None) -> list[dict]:
    """One observation and its recorded command chunk for each start."""
    root = root or pins.DATA_DIR
    frames = {}
    for key, stream in CAMERAS.items():
        path = root / f"success/videos/{stream}/chunk-000/file-000.mp4"
        got = decode_frames(path, [ep.first_frame[key] + s for s in starts])
        frames[key] = {s: got[ep.first_frame[key] + s] for s in starts}
    return [{
        "episode": ep.index, "start": s, "task": ep.caption,
        "images": {key: frames[key][s] for key in CAMERAS},  # uint8 HWC
        "state": ep.state[s].copy(),
        "target": ep.action[s:s + pins.CHUNK].copy(),
    } for s in starts]


def spaced_starts(ep: Episode, k: int) -> list[int]:
    """k allowed starts spread evenly over the episode (deterministic)."""
    allowed = ep.starts()
    if not allowed:
        return []
    pick = np.linspace(0, len(allowed) - 1, num=min(k, len(allowed))).round().astype(int)
    return [allowed[i] for i in pick]
