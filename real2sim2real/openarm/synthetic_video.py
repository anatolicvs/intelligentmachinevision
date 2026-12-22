"""Write a test video of the synthetic tabletop: the stand-in for a phone video of a real room.

The frames come from real2sim2real/fixtures/tabletop.py: a hand-held orbit around a table with four objects.
The truth (table height 0.74 m, object sizes) goes beside the video as JSON, so a run can check the scale.

    python -m real2sim2real.openarm.synthetic_video --out tabletop.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

FPS = 10


def write_video(frames: np.ndarray, path: Path, fps: int = FPS) -> dict:
    """Encode RGB frames (N, H, W, 3) as H.264 MP4 (yuv420p, the format of phone videos)."""
    import av
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        cc = getattr(st, "cctx", None) or st.codec_context
        cc.width, cc.height, cc.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        cc.options = {"crf": "18"}
        for f in frames:
            for pkt in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                c.mux(pkt)
        for pkt in st.encode():
            c.mux(pkt)
    return {"frames": int(len(frames)), "width": int(frames.shape[2]), "height": int(frames.shape[1]), "fps": fps}


def make(out: Path, n_frames: int = 60, width: int = 640, height: int = 480, seed: int = 0) -> dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from ..fixtures import tabletop as T
    cap = T.render(n_frames=n_frames, width=width, height=height, seed=seed)
    info = write_video(cap.images, out)
    truth = {"table_height_m": T.TABLE["height"], "table_half_m": list(T.TABLE["half"][:2]),
             "objects": [{"name": o[0], "shape": o[1], "size_m": list(o[2]), "mass_kg": o[5], "role": o[7]}
                         for o in T.OBJECTS],
             "labels": ["wooden table", "red tin", "blue mug", "green box", "yellow block"], "target": "tin",
             "focal_px": float(cap.K[0, 0, 0]) if cap.K.ndim == 3 else float(cap.K[0, 0]), **info}
    Path(out).with_suffix(".truth.json").write_text(json.dumps(truth, indent=1) + "\n")
    return truth


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    print(json.dumps(make(a.out, a.frames, seed=a.seed)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
