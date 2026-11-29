"""Lesson E: turn one trial video of the LIBERO client into one image with evenly spaced frames.

Plain words. vla/tools/libero_eval_client.py writes a video for each failure. A document cannot play a video.
This tool takes 8 frames, first to last, and puts them side by side: one look shows what the arm did.
The frames are the images that the policy got (224 x 224 pixels, the third-person camera).

Run with the Python of the LIBERO environment (it has imageio and an FFmpeg program), from the repository root:
  D=/data/dust/group/it/crystalsfirst/aytac/openpi
  $D/libero_venv/bin/python -I vla/tools/libero_video_sheet.py \
      $D/libero_eval/videos/26016090/libero_goal_task00_trial01_failure.mp4 \
      --out vla/figures/libero/failure_goal_task00_trial01.png
"""

from __future__ import annotations

import argparse

import numpy as np


def frame_indices(total: int, count: int) -> list:
    """`count` frame numbers from the first to the last frame, evenly spaced. Fewer if the video is shorter."""
    if total <= 0 or count <= 0:
        raise ValueError("need a video with frames and count > 0")
    return sorted({int(round(i)) for i in np.linspace(0, total - 1, min(count, total))})


def sheet(frames, count: int = 8, gap: int = 4) -> np.ndarray:
    """The selected frames side by side, with a white gap of `gap` pixels between two frames."""
    picked = [np.asarray(frames[i]) for i in frame_indices(len(frames), count)]
    white = np.full((picked[0].shape[0], gap, picked[0].shape[2]), 255, dtype=picked[0].dtype)
    parts = []
    for frame in picked:
        parts += [frame, white]
    return np.concatenate(parts[:-1], axis=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=8)
    args = ap.parse_args()
    import imageio

    frames = imageio.mimread(args.video, memtest=False)
    image = sheet(frames, args.frames)
    imageio.imwrite(args.out, image)
    print(f"{args.video}: {len(frames)} frames, frames {frame_indices(len(frames), args.frames)} -> {args.out} {image.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
