# SPDX-License-Identifier: Apache-2.0
"""Give the X2 drone of the ViPE lesson a stereo camera: re-render each ViPE flight with a second, right camera.

The left camera is the front camera of integrations/vipe/drone/render.py: the same flight, scene, size (640 x 480),
field of view (90 degrees, fx = fy = 240 px) and ground truth. The right camera sits BASELINE_M to the right along the
camera x axis. Both frames are rendered lossless. left_video/ holds the frames of the ViPE H.264 video, decoded, so the
monocular run of cuVSLAM reads the exact input of ViPE.

    MUJOCO_GL=egl $PY -m integrations.cuvslam.drone_stereo --videos $IMV_DATA/vipe_drone/videos \
        --out $IMV_DATA/cuvslam/drone --workers 32

$PY is the Python of the drone lesson environment. Output: one sequence folder for each video, in the layout of
track.py (left/, right/, left_video/, frames.csv, gt.npy, meta.json).
"""
from __future__ import annotations

import os

# One BLAS thread for each worker process: set before NumPy loads.
# ruff: noqa: E402
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import pathlib
import time

import numpy as np

BASELINE_M = 0.075  # a small stereo module; the X2 body is about 0.25 m wide
GRAY = np.array([0.299, 0.587, 0.114])


def _render_one(args) -> dict:
    video_dir, out_root = map(pathlib.Path, args)
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image

    from integrations.vipe.drone import conventions as CV
    from integrations.vipe.drone import scenes
    from integrations.vipe.drone.render import HEIGHT, WIDTH

    meta_v = json.loads((video_dir / "meta.json").read_text())
    out = out_root / video_dir.name
    if (out / "meta.json").exists():
        return json.loads((out / "meta.json").read_text())
    start = time.time()
    flight = np.load(video_dir.parent / "flights" / f"{meta_v['motion']}_s{meta_v['seed']:02d}.npz", allow_pickle=False)
    gt = np.load(video_dir / "gt.npz")
    qpos = gt["qpos"]
    model = scenes.build_render_model(meta_v["variant"], json.loads(str(flight["layout"])))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    opt = scenes.scene_option()
    cam = model.camera("front").id
    left_pos = model.cam_pos[cam].copy()
    rot_body_cam = np.zeros(9)
    mujoco.mju_quat2Mat(rot_body_cam, model.cam_quat[cam])
    right_pos = left_pos + BASELINE_M * rot_body_cam.reshape(3, 3)[:, 0]  # MuJoCo camera x = OpenCV camera x
    for sub in ("left", "right", "left_video"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    c2w = np.zeros((len(qpos), 4, 4))
    for k in range(len(qpos)):
        data.qpos[:7] = qpos[k]
        data.qvel[:] = 0.0
        for side, pos in (("left", left_pos), ("right", right_pos)):
            model.cam_pos[cam] = pos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam, scene_option=opt)
            gray = np.clip(renderer.render().astype(float) @ GRAY, 0, 255).astype(np.uint8)
            Image.fromarray(gray).save(out / side / f"{k:06d}.png")
            if side == "left":
                c2w[k] = CV.c2w_opencv(data.cam_xpos[cam], data.cam_xmat[cam])
    renderer.close()
    reader = imageio.get_reader(video_dir / f"{video_dir.name}.mp4")
    for k, rgb in enumerate(reader):
        Image.fromarray(np.clip(np.asarray(rgb, float) @ GRAY, 0, 255).astype(np.uint8)).save(
            out / "left_video" / f"{k:06d}.png")
    reader.close()
    fps = int(gt["fps"])
    (out / "frames.csv").write_text("frame,t_ns\n" + "".join(f"{k},{round(k * 1e9 / fps)}\n" for k in range(len(qpos))))
    np.save(out / "gt.npy", c2w)
    fx, fy, cx, cy = (float(v) for v in gt["K"])
    meta = {"name": video_dir.name, "condition": {"variant": meta_v["variant"], "motion": meta_v["motion"],
                                                   "seed": meta_v["seed"]},
            "width": WIDTH, "height": HEIGHT, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "baseline_m": BASELINE_M,
            "fps": fps, "frames": len(qpos), "path_length_m": meta_v["path_length_m"],
            "gt_matches_vipe_m": float(np.abs(c2w - gt["c2w"]).max()), "render_s": round(time.time() - start, 2)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--videos", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", help="video names, for a quick test")
    args = ap.parse_args()
    dirs = sorted(d for d in args.videos.iterdir() if (d / "meta.json").exists() and (not args.only or d.name in args.only))
    start = time.time()
    with mp.get_context("spawn").Pool(min(args.workers, len(dirs))) as pool:
        metas = pool.map(_render_one, [(str(d), str(args.out)) for d in dirs])
    worst = max(m["gt_matches_vipe_m"] for m in metas)
    print(json.dumps({"videos": len(metas), "seconds": round(time.time() - start, 1), "max_gt_difference": worst}))


if __name__ == "__main__":
    main()
