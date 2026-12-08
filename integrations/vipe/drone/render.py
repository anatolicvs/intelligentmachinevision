"""Render the X2 front-camera videos with exact ground truth: RGB video, depth, intrinsics and pose of each frame.

    MUJOCO_GL=egl $PY -m integrations.vipe.drone.render --out $IMV_DATA/vipe_drone/videos --seeds 10 \
        --policy $IMV_DATA/drone_mujoco/runs/26187208/AB_s0/final.pt --workers 16

$PY is the Python of the drone lesson environment (integrations/drone_mujoco/rl/requirements.lock.txt). Output:

  OUT/flights/MOTION_sSEED.npz          body poses of the flight, scene-independent (qpos, layout, info)
  OUT/flights.json                      every flight, also the PPO seeds that crashed and were left out
  OUT/VARIANT-MOTION-sSEED/VIDEO.mp4    the video that ViPE reads, H.264, 25 frames each second
  OUT/VARIANT-MOTION-sSEED/gt.npz       c2w (N, 4, 4) OpenCV camera-to-world; K (4,) fx, fy, cx, cy;
                                        depth (N, H, W) float16, metres along the camera axis; zfar; qpos
  OUT/VARIANT-MOTION-sSEED/meta.json    variant, motion, seed, size, field of view, flight info, timings

The same flight goes into both variants, so a comparison of "plain" and "textured" is paired.
"""

from __future__ import annotations

import os

# One BLAS thread for each worker process: set before NumPy loads, so the imports below come late.
# ruff: noqa: E402
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 640, 480


def video_name(variant: str, motion: str, seed: int) -> str:
    return f"{variant}-{motion}-s{seed:02d}"


def _flight_job(args) -> dict:
    motion, seed, policy, out = args
    from integrations.vipe.drone import flights as FL

    path = Path(out) / "flights" / f"{motion}_s{seed:02d}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {"motion": motion, "seed": seed, "path": str(path), **json.loads(str(z["info"]))}
    start = time.time()
    fl = FL.ppo(seed, policy) if motion == "ppo" else FL.scripted(motion, seed)
    info = dict(fl.info, frames=len(fl.qpos), compute_s=round(time.time() - start, 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, qpos=fl.qpos, fps=fl.fps, layout=json.dumps(fl.layout), info=json.dumps(info))
    return {"motion": motion, "seed": seed, "path": str(path), **info}


def _render_job(args) -> dict:
    flight_path, variant, motion, seed, out = args
    import imageio.v2 as imageio
    import mujoco

    from integrations.vipe.drone import conventions as CV
    from integrations.vipe.drone import scenes

    name = video_name(variant, motion, seed)
    folder = Path(out) / name
    if (folder / "meta.json").exists():
        return json.loads((folder / "meta.json").read_text())
    start = time.time()
    z = np.load(flight_path, allow_pickle=False)
    qpos, fps, layout = z["qpos"], int(z["fps"]), json.loads(str(z["layout"]))
    model = scenes.build_render_model(variant, layout)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    opt = scenes.scene_option()
    cam = model.camera("front")
    fovy = float(model.cam_fovy[cam.id])
    K = CV.intrinsics(fovy, WIDTH, HEIGHT)
    n = len(qpos)
    rgb = np.zeros((n, HEIGHT, WIDTH, 3), np.uint8)
    depth = np.zeros((n, HEIGHT, WIDTH), np.float16)
    c2w = np.zeros((n, 4, 4))
    for k in range(n):
        data.qpos[:7] = qpos[k]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        renderer.disable_depth_rendering()
        renderer.update_scene(data, camera=cam.id, scene_option=opt)
        rgb[k] = renderer.render()
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=cam.id, scene_option=opt)
        depth[k] = renderer.render()
        c2w[k] = CV.c2w_opencv(data.cam_xpos[cam.id], data.cam_xmat[cam.id])
    renderer.close()
    folder.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(folder / f"{name}.mp4", "ffmpeg", fps=fps, codec="libx264", quality=9, macro_block_size=8)
    for frame in rgb:
        writer.append_data(frame)
    writer.close()
    zfar = scenes.zfar_m(model)
    np.savez_compressed(folder / "gt.npz", c2w=c2w, K=K, depth=depth, zfar=zfar, qpos=qpos, fps=fps, fovy=fovy)
    sky = CV.sky_mask(depth.astype(np.float32), zfar)
    centres = c2w[:, :3, 3]
    meta = {
        "name": name,
        "variant": variant,
        "motion": motion,
        "seed": seed,
        "frames": n,
        "fps": fps,
        "width": WIDTH,
        "height": HEIGHT,
        "fovy_deg": fovy,
        "K": K.tolist(),
        "zfar_m": zfar,
        "sky_fraction": float(sky.mean()),
        "path_length_m": float(np.sum(np.linalg.norm(np.diff(centres, axis=0), axis=1))),
        "flight": json.loads(str(z["info"])),
        "render_s": round(time.time() - start, 2),
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv=None) -> int:
    from integrations.vipe.drone import flights as FL
    from integrations.vipe.drone import scenes

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=10, help="flights for each motion")
    ap.add_argument("--policy", default=None, help="PPO checkpoint (.pt) or export (.onnx, .safetensors)")
    ap.add_argument("--motions", nargs="*", default=list(FL.MOTIONS))
    ap.add_argument("--variants", nargs="*", default=list(scenes.VARIANTS))
    ap.add_argument("--ppo-tries", type=int, default=3, help="PPO seeds tried = ppo-tries x seeds")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if "ppo" in a.motions and not a.policy:
        ap.error("--policy is needed for the motion ppo")
    jobs = []
    for m in a.motions:
        n = a.seeds * a.ppo_tries if m == "ppo" else a.seeds
        jobs += [(m, s, a.policy, str(a.out)) for s in range(n)]
    ctx = mp.get_context("spawn")  # each worker opens its own EGL context
    start = time.time()
    with ctx.Pool(a.workers) as pool:
        records = pool.map(_flight_job, jobs, chunksize=1)
    chosen = []
    for m in a.motions:
        recs = sorted((r for r in records if r["motion"] == m), key=lambda r: r["seed"])
        ok = [r for r in recs if m != "ppo" or r.get("success")]
        chosen += ok[: a.seeds]
    summary = {
        "flights": records,
        "chosen": [(r["motion"], r["seed"]) for r in chosen],
        "ppo_tried": sum(r["motion"] == "ppo" for r in records),
        "ppo_success": sum(bool(r.get("success")) for r in records if r["motion"] == "ppo"),
        "flight_seconds": round(time.time() - start, 1),
    }
    renders = [(r["path"], v, r["motion"], r["seed"], str(a.out)) for r in chosen for v in a.variants]
    start = time.time()
    with ctx.Pool(a.workers) as pool:
        metas = pool.map(_render_job, renders, chunksize=1)
    summary["render_seconds"] = round(time.time() - start, 1)
    summary["videos"] = [m["name"] for m in metas]
    (a.out / "flights.json").write_text(json.dumps(summary, indent=1))
    print(f"flights: {len(records)}, PPO successes {summary['ppo_success']}/{summary['ppo_tried']}; "
          f"videos: {len(metas)}; render {summary['render_seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
