"""Smoke test: the quick start of ArtiFixer on one small COLMAP scene (README of nv-tlabs/ArtiFixer at 753543c,
section "Quick start", steps 3 and 4), in the environment artifixer. It gives the seconds, the frame count,
and PSNR, SSIM and LPIPS of the corrected clip against the photos.

    $IMV_DATA/real2sim2real/envs/artifixer/bin/python -m real2sim2real.experiments.artifixer_smoke \\
        --scene SCENE --tag 1p3b --metric-scale SCALE

SCENE holds images/ and sparse/0/{cameras,images,points3D}.bin. All photos are anchors and the model corrects the full clip.
SCALE is in metres per COLMAP unit. Without it the quick start asks MoGe-2 for the scale, and its repository
Ruicheng/moge-2-vitl-normal on the Hugging Face Hub holds no weights (2026-12-28).
It writes $IMV_DATA/artifixer/smoke/runs/<scene>_<tag>/summary.json. No file in results/ comes from this program.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from real2sim2real.experiments.artifixer_bench import imv_data, run, score_folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--tag", default="1p3b")
    ap.add_argument("--checkpoint", default=str(imv_data() / "artifixer" / "checkpoints" / "artifixer-1.3b.pt"))
    ap.add_argument("--model-id", dest="model_id", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    ap.add_argument("--out", default=None)
    ap.add_argument("--metric-scale", dest="metric_scale", type=float, default=None,
                    help="metres per COLMAP unit; the upstream default (MoGe-2) fails: its weights are no longer on the Hub")
    a = ap.parse_args(argv)
    scene = Path(a.scene)
    out = Path(a.out or imv_data() / "artifixer" / "smoke" / "runs" / f"{scene.name}_{a.tag}")
    root = out / "prep" / scene.name
    t0 = time.time()
    run([sys.executable, "-m", "data_processing.prepare_colmap_artifixer_inputs", "--colmap_dir", str(scene),
         "--output_root", str(root), "--captioning_model_id", "Qwen/Qwen3-VL-4B-Instruct",
         "--text_encoder_model_id", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
         *(["--metric_scale", str(a.metric_scale)] if a.metric_scale else [])], out / "prep.log")
    t1 = time.time()
    run([sys.executable, "-m", "model_eval.run_inference", "--evalset", "reconstructed_colmap",
         "--checkpoint", a.checkpoint, "--model_id", a.model_id, "--save_dir", str(out / "corrected"),
         "--render_name", f"smoke-{a.tag}", "--split_path", str(root / "split.json"),
         "--render_trajectory", "all_frames"], out / "inference.log")
    t2 = time.time()
    frames = sorted((out / "corrected").rglob(f"{scene.name}/video_frames/batch_0000/pred/*.png"))
    gts = sorted((out / "corrected").rglob(f"{scene.name}/video_frames/batch_0000/gt/*.png"))
    rend = sorted((out / "corrected").rglob(f"{scene.name}/video_frames/batch_0000/rendered/*.png"))
    s_pred = score_folder(frames, gts) if frames and len(frames) == len(gts) else None
    s_rend = score_folder(rend, gts) if rend and len(rend) == len(gts) else None
    import torch
    summary = {"scene": scene.name, "tag": a.tag, "metric_scale": a.metric_scale, "checkpoint": Path(a.checkpoint).name, "model_id": a.model_id,
               "prepare_seconds": round(t1 - t0, 1), "inference_seconds": round(t2 - t1, 1),
               "corrected_frames": len(frames),
               "corrected_vs_photo": {k: s_pred[k]["mean"] for k in ("psnr", "ssim", "lpips")} if s_pred else None,
               "render_vs_photo": {k: s_rend[k]["mean"] for k in ("psnr", "ssim", "lpips")} if s_rend else None,
               "gpu": torch.cuda.get_device_name(0),
               "slurm_job": os.environ.get("SLURM_JOB_ID")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
