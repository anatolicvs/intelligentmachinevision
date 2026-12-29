"""Turn a ViPE output of a phone video into a scene folder for train_splat.py (images/ and a COLMAP sparse/0).

ViPE (NVIDIA, arXiv 2508.10934; lesson integrations/vipe/README.md) writes, for a video NAME (vipe/utils/io.py):
  pose/NAME.npz        data (N, 4, 4) camera-to-world, OpenCV axes; inds (N,) frame numbers     (io.py L146-L164)
  intrinsics/NAME.npz  data (N, 4) fx, fy, cx, cy in pixels of the video; inds (N,)             (io.py L183-L205)
  depth/NAME.zip       one EXR per frame, channel "Z", metric depth along the camera axis (m)   (io.py L252-L277)
  rgb/NAME.mp4         the frames

This script keeps every --every-th frame and writes:
  images/frame_NNNNN.jpg   the kept frames
  sparse/0/{cameras,images,points3D}.bin   one PINHOLE camera per frame; points: the metric depth maps
                           back-projected at --points pixels per frame (the 3DGS initialisation)
  scene_meta.json          {"metric": true}: ViPE poses are in metres, so align.py keeps the scale (s = 1)

Run it with the Python of the ViPE environment (it has OpenEXR):
  $IMV_DATA/vipe/venv/bin/python -m integrations.drone_mujoco.splat.prepare_vipe --vipe OUT/dense --name NAME \
      --out $IMV_DATA/drone_splat/data/own/my_room --every 3
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from integrations.drone_mujoco.splat.colmap_io import Camera, rotmat_to_qvec, write_sparse


def read_depth_zip(path: Path) -> dict:
    """Frame number -> metric depth (H, W) float32 from ViPE's zipped EXR files (channel Z, float16)."""
    import Imath
    import OpenEXR

    out = {}
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            with z.open(name) as f:
                exr = OpenEXR.InputFile(f)
                dw = exr.header()["dataWindow"]
                w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
                raw = exr.channel("Z", Imath.PixelType(Imath.PixelType.HALF))
                out[int(name.split(".")[0])] = np.frombuffer(raw, np.float16).reshape(h, w).astype(np.float32)
    return out


def read_frames(path: Path, keep: set) -> dict:
    cap = cv2.VideoCapture(str(path))
    frames, i = {}, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i in keep:
            frames[i] = bgr
        i += 1
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vipe", type=Path, required=True, help="ViPE output folder (pipeline.output.path)")
    ap.add_argument("--name", required=True, help="artifact name: the video file name without .mp4")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--points", type=int, default=400, help="back-projected depth pixels per kept frame")
    ap.add_argument("--max-depth", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pose = np.load(a.vipe / "pose" / f"{a.name}.npz")
    intr = np.load(a.vipe / "intrinsics" / f"{a.name}.npz")
    c2w = dict(zip(pose["inds"].tolist(), pose["data"]))
    K = dict(zip(intr["inds"].tolist(), intr["data"]))
    keep = sorted(set(c2w) & set(K))[:: a.every]
    depth = read_depth_zip(a.vipe / "depth" / f"{a.name}.zip")
    frames = read_frames(a.vipe / "rgb" / f"{a.name}.mp4", set(keep))
    keep = [i for i in keep if i in frames and i in depth]
    rng = np.random.default_rng(a.seed)
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    cams, rows, pts, cols = {}, [], [], []
    for cid, i in enumerate(keep, start=1):
        bgr = frames[i]
        h, w = bgr.shape[:2]
        fx, fy, cx, cy = K[i]
        cams[cid] = Camera("PINHOLE", w, h, np.array([fx, fy, cx, cy], dtype=np.float64))
        name = f"frame_{i:05d}.jpg"
        cv2.imwrite(str(a.out / "images" / name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        T = c2w[i]
        R_wc = T[:3, :3].T  # world-to-camera rotation
        t_wc = -R_wc @ T[:3, 3]
        rows.append((name, cid, rotmat_to_qvec(R_wc), t_wc))
        d = depth[i]
        if d.shape != (h, w):
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
        v, u = rng.integers(0, h, a.points), rng.integers(0, w, a.points)
        z = d[v, u]
        ok = np.isfinite(z) & (z > 0.05) & (z < a.max_depth)
        u, v, z = u[ok], v[ok], z[ok]
        Xc = np.stack([(u + 0.5 - cx) / fx * z, (v + 0.5 - cy) / fy * z, z], 1)  # ViPE K: pixel centres + 0.5
        pts.append(Xc @ T[:3, :3].T + T[:3, 3])
        cols.append(bgr[v, u, ::-1])
    write_sparse(a.out / "sparse" / "0", cams, rows, np.concatenate(pts), np.concatenate(cols).astype(np.uint8))
    meta = {"metric": True, "source": "ViPE", "frames": len(keep), "every": a.every,
            "points": int(sum(len(p) for p in pts)), "image_size": [int(w), int(h)]}
    (a.out / "scene_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
