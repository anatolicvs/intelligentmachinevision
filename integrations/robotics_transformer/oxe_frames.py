"""Real frames for the RT-1 checkpoint run: N camera frames of one Open X-Embodiment episode (ours).

Dataset: the LeRobot port lerobot/utokyo_xarm_pick_and_place (Apache-2.0) in $IMV_DATA/oxe/utokyo_xarm_pick_and_place.
Get it with: python3 -I tools/hf_dataset_mirror.py lerobot/utokyo_xarm_pick_and_place "$IMV_DATA/oxe/utokyo_xarm_pick_and_place"
Two steps, because the parquet reader and the AV1 video decoder are in two pixi environments:

  pixi run --frozen -e pora  python integrations/robotics_transformer/oxe_frames.py meta   --out META.json
  pixi run --frozen -e media python integrations/robotics_transformer/oxe_frames.py frames --meta META.json --out FRAMES.npz

meta    (polars) the task text, the frame range of the episode in the video, and the 7-number dataset actions.
        It reads the parquet and video files of the episode, with the path templates of meta/info.json.
frames  (PyAV with libdav1d) decodes the frames of camera "observation.images.image" at their size (224 x 224).
        checkpoint_infer.py --frames resizes them to the RT-1 input size 256 x 320 like the OXE RT-1-X colab:
        tf.image.resize_with_pad, so the aspect ratio stays and black bars fill the sides.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path(os.environ.get("IMV_DATA", os.path.expanduser("~/imv_data"))) / "oxe" / "utokyo_xarm_pick_and_place"
CAMERA = "observation.images.image"


def episode_row(root: Path, episode: int) -> dict:
    """The row of one episode in meta/episodes/chunk-*/file-*.parquet (LeRobot v3: one row per episode)."""
    import polars as pl

    for path in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        rows = pl.read_parquet(path).filter(pl.col("episode_index") == episode).to_dicts()
        if rows:
            return rows[0]
    raise ValueError(f"episode {episode} is not in {root.name}")


def meta(root: Path, episode: int, frames: int) -> dict:
    import polars as pl

    info = json.loads((root / "meta" / "info.json").read_text())
    tasks = pl.read_parquet(root / "meta" / "tasks.parquet")
    row = episode_row(root, episode)
    data_file = info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
    video_file = info["video_path"].format(video_key=CAMERA, chunk_index=row[f"videos/{CAMERA}/chunk_index"],
                                           file_index=row[f"videos/{CAMERA}/file_index"])
    data = pl.read_parquet(root / data_file)
    first = row["dataset_from_index"]
    steps = data.filter(pl.col("episode_index") == episode).sort("frame_index").head(frames)
    task_index = int(steps["task_index"][0])
    task = tasks.filter(pl.col("task_index") == task_index)["task"][0]
    return {
        "dataset": root.name, "codebase_version": info["codebase_version"], "fps": info["fps"],
        "episode_index": episode, "episode_length": row["length"], "dataset_from_index": first,
        "data_file": data_file, "camera": CAMERA, "video_file": video_file,
        "video_from_timestamp": row[f"videos/{CAMERA}/from_timestamp"],
        "frame_index": steps["frame_index"].to_list(), "timestamp": steps["timestamp"].to_list(),
        "task": task, "dataset_actions": [list(map(float, a)) for a in steps["action"].to_list()],
    }


def frames(root: Path, meta_info: dict) -> dict:
    import av

    wanted = [meta_info["video_from_timestamp"] + t for t in meta_info["timestamp"]]
    out = []
    with av.open(str(root / meta_info["video_file"])) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context.name
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base)
            if len(out) < len(wanted) and abs(t - wanted[len(out)]) < 0.5 / meta_info["fps"]:
                out.append(frame.to_ndarray(format="rgb24"))
            if len(out) == len(wanted) or t > wanted[-1] + 1.0:
                break
    if len(out) != len(wanted):
        raise RuntimeError(f"decoded {len(out)} of {len(wanted)} frames")
    images = np.stack(out).astype(np.uint8)
    return {"images": images, "source_size": np.array(images.shape[1:3]), "codec": np.array(codec),
            "frame_index": np.array(meta_info["frame_index"]), "dataset_actions": np.array(meta_info["dataset_actions"], np.float32)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["meta", "frames"])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--meta", type=Path, help="the JSON file of the meta step (for the frames step)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.step == "meta":
        result = meta(args.root, args.episode, args.frames)
        args.out.write_text(json.dumps(result, indent=1) + "\n")
        print(f"[oxe_frames] episode {result['episode_index']}: {len(result['frame_index'])} frames, task {result['task']!r}")
    else:
        result = frames(args.root, json.loads(args.meta.read_text()))
        np.savez_compressed(args.out, **result)
        print(f"[oxe_frames] {result['images'].shape} uint8 from {result['source_size'].tolist()} frames ({result['codec']})")


if __name__ == "__main__":
    main()
