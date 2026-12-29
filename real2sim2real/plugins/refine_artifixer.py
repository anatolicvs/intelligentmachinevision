"""Refine stage: ArtiFixer repairs the splat renders, ArtiFixer3D distills them into a new splat.

Input: the selected recon plugin must be recon.3dgrut (its folder holds the upstream scene root: 3DGUT checkpoint,
renders, opacity, caption, split.json). Runs in the environment `artifixer` (published container).

1. ArtiFixer (`model_eval.run_inference`, 4-step causal model with a KV cache): images for the held-out frames
   (the "targets"), conditioned on the render, the opacity, the camera rays, up to 12 reference photos and the
   caption. `render_trajectory` all_frames keeps the capture order, so the video model sees one smooth clip.
2. ArtiFixer3D (`data_processing.run_artifixer3d`): a new 3DGUT splat from the real photos and the ArtiFixer
   images (upstream config `apps/colmap_3dgut_sparse_mcmc_lpips`: the generated views get an LPIPS loss only).
3. ArtiFixer3D+ (`plus`, optional): ArtiFixer again on the renders of the new splat.
4. Scores of the held-out frames against their photos (upstream PSNR, SSIM, LPIPS kernels).

What it changes: pixels of the renders (1, 3) and, through the distillation (2), the Gaussians of the splat.
The physics stages read meshes from depth and masks, not from these pixels.

Weights: nvidia/ArtiFixer under the NVIDIA OneWay Noncommercial License (research use only), downloaded by
envs/artifixer.sh. Output folder: `fix/`, `artifixer3d/`, `plus/` (upstream layouts), `ckpt_last.pt` (link to the
distilled 3DGUT checkpoint, read by core/gaussian_data.py), `cameras.json`, `metrics.json`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from .recon_3dgrut import SCENE_ID, link_tensorboard, run_logged, score

DEFAULT_CHECKPOINT = "artifixer-1.3b.pt"
DEFAULT_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"


def checkpoint_path(params: dict) -> Path:
    root = Path(os.environ.get("ARTIFIXER_ROOT", Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")) / "artifixer"))
    p = Path(params.get("checkpoint", DEFAULT_CHECKPOINT))
    return p if p.is_absolute() else root / "checkpoints" / p


def inference_command(split: Path, save_dir: Path, render_name: str, params: dict) -> list[str]:
    """The upstream inference call with the released KV-cache geometry 7/21/7 (docs/inference.md of ArtiFixer, "Wan 2.1")."""
    return [sys.executable, "-m", "model_eval.run_inference", "--evalset", "reconstructed_colmap",
            "--checkpoint", str(checkpoint_path(params)), "--model_id", params.get("model_id", DEFAULT_MODEL_ID),
            "--save_dir", str(save_dir), "--render_name", render_name, "--split_path", str(split),
            "--render_trajectory", params.get("render_trajectory", "all_frames"),
            "--inference_pipeline", "kv_cache", "--num_inference_steps", str(params.get("num_inference_steps", 4)),
            "--frames_per_block", "7", "--local_attn_size", "21", "--sink_size", "7",
            "--camera_pose_alignment", "mean", "--seed", str(params.get("seed", 42))]


def distill_command(scene_root: Path, frames_dir: Path, out_root: Path, params: dict) -> list[str]:
    return [sys.executable, "-m", "data_processing.run_artifixer3d", "--scene_root", str(scene_root),
            "--artifixer_frames_dir", str(frames_dir), "--output_root", str(out_root),
            "--artifixer3d_plus_inference_split_path", str(out_root / "split_artifixer3d_plus.json"),
            "--artifixer3d_steps", str(params.get("distill_steps", 30000))]


def pred_dir(save_dir: Path) -> Path:
    """The folder of the target frames: <save_dir>/<run folder>/<scene>/frames/batch_0000/pred (ArtiFixer README, section 4)."""
    hits = sorted(Path(save_dir).rglob(f"{SCENE_ID}/frames/batch_0000/pred"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one pred folder under {save_dir}, found {len(hits)}")
    return hits[0]


def held_out_frames(scene_root: Path) -> list[int]:
    split = json.loads((scene_root / "split.json").read_text())["test"][SCENE_ID]
    n = len(json.loads((scene_root / split["transforms_path"]).read_text())["frames"])
    train = set(json.loads((scene_root / split["selected_indices_path"]).read_text()))
    return [i for i in range(n) if i not in train]


def run(scene: Path, out: Path, params: dict) -> dict:
    from ..core.bundle import SceneBundle
    sb = SceneBundle(scene)
    out = Path(out)
    if sb.selected("recon") != "recon.3dgrut":
        raise ValueError(f"refine.artifixer needs recon.3dgrut as the selected recon plugin, not {sb.selected('recon')}")
    recon = sb.stage_dir("recon")
    scene_root = recon / "artifixer_scene" / SCENE_ID
    held = held_out_frames(scene_root)
    if not held:
        raise ValueError("recon.3dgrut held out no frame: ArtiFixer3D needs at least one target (set test_every)")
    log = out / "upstream.log"
    name = f"{Path(params.get('checkpoint', DEFAULT_CHECKPOINT)).stem}_seed{params.get('seed', 42)}"
    secs = {"fix": run_logged(inference_command(scene_root / "split.json", out / "fix", name, params), log)}
    frames = pred_dir(out / "fix")
    secs["distill"] = run_logged(distill_command(scene_root, frames, out / "artifixer3d", params), log)
    plus_split = out / "artifixer3d" / "split_artifixer3d_plus.json"
    plus_entry = json.loads(plus_split.read_text())["test"][SCENE_ID]
    scores = {"base_3dgut": score(scene_root / json.loads((scene_root / "split.json").read_text())["test"][SCENE_ID]
                                  ["render_dir"], scene_root, held),
              "artifixer": score(frames, scene_root, held),
              "artifixer3d": score(plus_split.parent / plus_entry["render_dir"], scene_root, held)}
    if params.get("plus", True):
        secs["plus"] = run_logged(inference_command(plus_split, out / "plus", name + "_plus", params), log)
        scores["artifixer3d_plus"] = score(pred_dir(out / "plus"), scene_root, held)
    ckpt = next((out / "artifixer3d").rglob("ckpt_*.pt"))
    link = out / "ckpt_last.pt"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(ckpt.relative_to(out))
    link_tensorboard(out / "artifixer3d", params.get("tensorboard_dir"))
    (out / "cameras.json").write_text((recon / "cameras.json").read_text())
    metrics = {"held_out_frames": len(held), "scores": scores, "seconds": secs, "corrected_frames": str(frames.relative_to(out)),
               "distilled_checkpoint": str(ckpt.relative_to(out)), "checkpoint": checkpoint_path(params).name,
               "license": "ArtiFixer weights: NVIDIA OneWay Noncommercial License (research use only)",
               "params": params}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    flat = {f"{k}_{m}": (v or {}).get(m) for k, v in scores.items() for m in ("psnr", "ssim", "lpips")}
    return {"held_out_frames": len(held), **flat, "seconds_total": float(np.sum(list(secs.values())))}
