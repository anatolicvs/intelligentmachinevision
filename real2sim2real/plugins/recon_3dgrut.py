"""Reconstruction stage with 3DGRUT (3DGUT renderer): the splat that ArtiFixer reads, in the metric world.

The plugin runs in the environment `artifixer` (the published ArtiFixer container, `envs/artifixer.sh`). It hands
the scene to the upstream scene preparation of nv-tlabs/ArtiFixer (`data_processing/prepare_colmap_artifixer_inputs`,
commit 753543c), which trains the splat with the upstream code and config:

1. COLMAP folder: every frame of the selected cameras.json (metric stage, else poses stage) is resampled to one
   shared pinhole camera (`artifixer_scene.py`; upstream needs one calibration). Start points: points.npz of the
   camera stage, else the metric or LiDAR depth.
2. Split: every `test_every`-th frame is held out (the rule of recon.gsplat). The held-out frames get no photo
   in training; ArtiFixer later writes images for them (they are its "targets").
3. Upstream phases prepare, reconstruct (3DGUT, config `apps/colmap_3dgut_sparse_mcmc`, `steps` iterations),
   render (RGB and opacity of all frames), scale (1.0 for a metric world, else MoGe-2 if `allow_moge` is set), caption (Qwen3-VL-4B).
4. Scores of the held-out frames: PSNR, SSIM, LPIPS with the upstream metric kernels.

Output folder: `colmap/` (input), `artifixer_scene/<scene id>/` (upstream scene root with split.json, 3DGUT
checkpoint, renders), `ckpt_last.pt` (link to the checkpoint, read by core/gaussian_data.py), `cameras.json`,
`metrics.json`. TensorBoard: 3DGRUT writes its own event files under `artifixer_scene/<id>/3dgrut_runs/`;
`tensorboard_dir` links them into `$TENSORBOARD_ROOT/real2sim2real/<run>`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import artifixer_scene as S

REPO = Path(__file__).resolve().parents[2]
ARTIFIXER_DIR = REPO / "third_party" / "ArtiFixer"
SCENE_ID = "scene"


def shared_size(width: int, height: int, max_side: int, multiple: int = 16) -> tuple[int, int]:
    """Size of the shared camera: longer side at most max_side, both sides multiples of `multiple` (Wan 2.1
    snaps frames to multiples of 16: docs/setup.md of ArtiFixer, "Hardware")."""
    s = min(1.0, max_side / max(width, height))
    w = max(multiple, int(width * s) // multiple * multiple)
    h = max(multiple, int(height * s) // multiple * multiple)
    return w, h


def holdout_mask(n: int, test_every: int) -> np.ndarray:
    """True for held-out frames: index % test_every == 0 (0: none). At least one train frame stays."""
    if not test_every:
        return np.zeros(n, bool)
    mask = np.arange(n) % test_every == 0
    if mask.all():
        raise ValueError("test_every leaves no train frame")
    return mask


def start_points(scene, cam_stage: str, views: list[S.View], cap, params: dict):
    """(xyz, rgb, source): points.npz of the camera stage, else depth back-projection (metric depth or LiDAR)."""
    from ..core.bundle import SceneBundle
    sb = SceneBundle(scene)
    pts = sb.stage_dir(cam_stage) / "points.npz"
    if pts.exists():
        d = np.load(pts)
        return d["xyz"], d["rgb"], f"{cam_stage}/{sb.selected(cam_stage)}/points.npz"
    depth_dir = sb.stage_dir("metric") / "depth" if sb.selected("metric") else None
    depths = []
    for v in views:
        i = int(v.name.split("_")[-1].split(".")[0]) - 1
        if cap.depth_paths:
            depths.append(cap.depth_m(i))
        elif depth_dir is not None and (depth_dir / f"Depth_{i + 1:06d}.png").exists():
            from PIL import Image
            depths.append(np.asarray(Image.open(depth_dir / f"Depth_{i + 1:06d}.png"), np.float32) / 1000.0)
        else:
            raise FileNotFoundError("no start points: the camera stage has no points.npz and there is no depth")
    xyz, rgb = S.points_from_depth(views, depths, params.get("points_per_view", 4000), params.get("seed", 0))
    return xyz, rgb, "depth back-projection"


def prep_command(colmap_dir: Path, scene_root: Path, train_file: Path, params: dict, metric: bool,
                 phases: str = "prepare,reconstruct,render,scale,caption") -> list[str]:
    """The upstream preparation call. A metric world passes --metric_scale 1.0 and skips MoGe-2 (CC-BY-NC-SA)."""
    cmd = [sys.executable, "-m", "data_processing.prepare_colmap_artifixer_inputs",
           "--colmap_dir", str(colmap_dir), "--output_root", str(scene_root),
           "--selected_image_names_file", str(train_file), "--phases", phases,
           "--captioning_model_id", params.get("captioner", "Qwen/Qwen3-VL-4B-Instruct"),
           "--text_encoder_model_id", params.get("text_encoder", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
           "--reconstruction_steps", str(params.get("steps", 10000))]
    if metric:
        cmd += ["--metric_scale", "1.0"]
    elif not params.get("allow_moge", False):
        raise ValueError("the world is not metric: run a metric plugin first, or set allow_moge (MoGe-2 is "
                         "CC-BY-NC-SA-4.0) to let upstream estimate the scale")
    return cmd


def run_logged(cmd: list[str], log: Path, cwd: Path = ARTIFIXER_DIR) -> float:
    t0 = time.time()
    with open(log, "a") as f:
        f.write("+ " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[2]} failed ({proc.returncode}); see {log}")
    return time.time() - t0


def score(pred_dir: Path, scene_root: Path, frames: list[int]) -> dict | None:
    """Mean PSNR, SSIM, LPIPS of `pred_dir/{i:05d}.png` against the prepared photos, with the upstream kernels."""
    if not frames:
        return None
    from ..experiments.artifixer_bench import score_folder
    split = json.loads((scene_root / "split.json").read_text())["test"][SCENE_ID]
    tf = json.loads((scene_root / split["transforms_path"]).read_text())
    gt = [scene_root / split["image_root"] / tf["frames"][i]["file_path"] for i in frames]
    s = score_folder([pred_dir / f"{i:05d}.png" for i in frames], gt)
    return {"n": s["n"], **{k: s[k]["mean"] for k in ("psnr", "ssim", "lpips")}}


def link_tensorboard(src_root: Path, dst: str | None) -> None:
    if not dst:
        return
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for ev in src_root.rglob("events.out.tfevents.*"):
        target = dst / ev.name
        if not target.exists():
            target.symlink_to(ev)


def run(scene: Path, out: Path, params: dict) -> dict:
    from ..core import capture as C
    from ..core import frames as F
    from ..core.bundle import SceneBundle
    from .poses import read_cameras
    sb = SceneBundle(scene)
    out = Path(out)
    cap = C.read(sb.capture_dir)
    cam_stage = "metric" if sb.selected("metric") else "poses"
    cams = read_cameras(sb.stage_dir(cam_stage) / "cameras.json")
    views = [S.View(cap.image_paths[i], F.convert_intrinsics(cams["K"][k], "opencv", "colmap"), cap.width, cap.height, cams["T_cw"][k], cap.image_paths[i].name)
             for k, i in enumerate(cams["index"])]
    test = holdout_mask(len(views), params.get("test_every", 8))
    W, H = shared_size(cap.width, cap.height, params.get("max_side", 960))
    xyz, rgb, src = start_points(scene, cam_stage, views, cap, params)
    info = S.write_scene(out / "colmap", views, W, H, xyz, rgb)
    train_file = out / "train_images.txt"
    train_file.write_text("\n".join(v.name for v, t in zip(views, test) if not t) + "\n")
    scene_root = out / "artifixer_scene" / SCENE_ID
    log = out / "upstream.log"
    secs = run_logged(prep_command(out / "colmap", scene_root, train_file, params, bool(cams.get("metric"))), log)
    ckpt = next(scene_root.glob(f"3dgrut_runs/**/ckpt_{params.get('steps', 10000)}.pt"))
    link = out / "ckpt_last.pt"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(ckpt.relative_to(out))
    link_tensorboard(scene_root / "3dgrut_runs", params.get("tensorboard_dir"))
    split = json.loads((scene_root / "split.json").read_text())["test"][SCENE_ID]
    held = [int(i) for i in np.flatnonzero(test)]
    base = score(scene_root / split["render_dir"], scene_root, held)
    (out / "cameras.json").write_text((sb.stage_dir(cam_stage) / "cameras.json").read_text())
    metrics = {"frames": len(views), "test_frames": len(held), "image_size": [W, H], "shared_f": info["f"],
               "start_points": int(len(xyz)), "start_points_source": src, "steps": params.get("steps", 10000),
               "prepare_seconds": secs, "held_out": base, "checkpoint": str(ckpt.relative_to(out)),
               "world": cams["world"], "params": params}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    return {"frames": len(views), "test_frames": len(held), "start_points": int(len(xyz)),
            "psnr_mean": base["psnr"] if base else None, "ssim_mean": base["ssim"] if base else None,
            "lpips_mean": base["lpips"] if base else None, "prepare_seconds": secs,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
