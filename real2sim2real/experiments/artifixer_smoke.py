"""Smoke test: the upstream ArtiFixer quick start on one small COLMAP scene (README of nv-tlabs/ArtiFixer at 753543c,
section "Quick start", steps 3 and 4), inside the ArtiFixer container.

All photos are anchors and the model corrects the full clip (`--render_trajectory all_frames`). The quick start
estimates the metric scale with MoGe-2 by default; the MoGe-2 repositories on the Hugging Face Hub hold no weights
any more (checked 2026-12-18), so pass `--metric-scale` (for the kitchen scan of real2sim2real: the scale of its
metric.mono_depth stage).
The scene folder holds images/ and sparse/0/{cameras,images,points3D}.bin with one PINHOLE camera.

    $IMV_DATA/real2sim2real/envs/artifixer/bin/python -m real2sim2real.experiments.artifixer_smoke \\
        --scene $IMV_DATA/artifixer/smoke/kitchen_vggt --tag 1p3b --metric-scale 0.18594109631081351

Output: $IMV_DATA/artifixer/smoke/runs/<scene>_<tag>/ (prepared scene, corrected video frames) and
summary.json there: wall times, frame counts, PSNR and SSIM of the corrected clip against the photos.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from real2sim2real.experiments.artifixer_bench import ARTIFIXER_DIR, imv_data, run, score_folder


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
               "gpu": torch.cuda.get_device_name(0), "peak_mem_note": "see gpu_util.csv of the job",
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "artifixer_dir": str(ARTIFIXER_DIR.name)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
