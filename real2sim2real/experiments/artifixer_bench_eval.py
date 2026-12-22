"""Scores of the ArtiFixer benchmark (stage `eval` of artifixer_bench.py): one JSON file for all variants.

Methods and their images at the test frames (index i = position in the prepared transforms.json):

    base         prep/<scene>/recon_results/.../ours_10000/{i:05d}.png   the 3DGUT splat of the 160 train photos
    artifixer    fix/<tag>_seed<s>/.../frames/batch_0000/pred/{i:05d}.png
    artifixer3d  artifixer3d/<tag>_seed<s>/... render folder named in split_artifixer3d_plus.json
    artifixer3d+ plus/<tag>_seed<s>/.../frames/batch_0000/pred/{i:05d}.png

The ground truth is the test photo resampled to the shared camera (colmap/images/<name>), the same image that
`prep` hands to ArtiFixer as rgb_gt. All methods are scored at the size of the shared camera.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from real2sim2real.experiments.artifixer_bench import ARTIFIXER_DIR, REPO, imv_data, score_folder


BENCHMARKS = {
    "eyeful": "Eyeful Tower kitchen (MIT): train = rig cameras 16, 18, 19, 20, 21 at every 10th shot (160 photos); "
              "test = rig camera 17 at all 318 shots",
    "mipnerf360": "Mip-NeRF 360 scene (no license stated; research use): test = every 8th photo by name; "
                  "train = 9 other photos by farthest point sampling of the camera centres",
}


def git_head(path: Path) -> str | None:
    out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or None


def sha256(path: Path, cache: Path) -> str:
    """SHA-256 of a large file, cached beside the benchmark (the checkpoints are 6.7 GB and 67.6 GB)."""
    known = json.loads(cache.read_text()) if cache.exists() else {}
    key = f"{path}:{path.stat().st_size}:{int(path.stat().st_mtime)}"
    if key not in known:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        known[key] = h.hexdigest()
        cache.write_text(json.dumps(known, indent=1) + "\n")
    return known[key]


def test_frames(prep: Path) -> tuple[list[int], list[str], dict]:
    split = json.loads((prep / "split.json").read_text())["test"]
    (scene_id, entry), = split.items()
    transforms = json.loads((prep / entry["transforms_path"]).read_text())
    selected = set(json.loads((prep / entry["selected_indices_path"]).read_text()))
    idx = [i for i in range(len(transforms["frames"])) if i not in selected]
    image_root = prep / entry["image_root"]
    gt = [str(image_root / transforms["frames"][i]["file_path"]) for i in idx]
    return idx, gt, entry


def one_dir(root: Path, pattern: str) -> Path | None:
    hits = sorted(root.rglob(pattern)) if root.exists() else []
    return hits[0] if len(hits) == 1 else None


def evaluate(args) -> dict:
    root = Path(args.out)
    prep = root / "prep" / args.scene_id
    idx, gt, entry = test_frames(prep)
    gt_paths = [Path(p) for p in gt]
    methods = {"base_3dgut": prep / entry["render_dir"]}
    for run in sorted(p.name for p in (root / "fix").glob("*")) if (root / "fix").exists() else []:
        methods[f"artifixer_{run}"] = one_dir(root / "fix" / run, f"{args.scene_id}/frames/batch_0000/pred")
        plus_split = root / "artifixer3d" / run / "split_artifixer3d_plus.json"
        if plus_split.exists():
            e = json.loads(plus_split.read_text())["test"][args.scene_id]
            methods[f"artifixer3d_{run}"] = plus_split.parent / e["render_dir"]
        methods[f"artifixer3d_plus_{run}"] = one_dir(root / "plus" / run, f"{args.scene_id}/frames/batch_0000/pred")
    scores = {}
    for name, folder in methods.items():
        if folder is None:
            continue
        preds = [Path(folder) / f"{i:05d}.png" for i in idx]
        if not all(p.exists() for p in preds):
            print(f"[eval] {name}: {sum(p.exists() for p in preds)} of {len(preds)} frames; skipped", flush=True)
            continue
        t0 = time.time()
        scores[name] = score_folder(preds, gt_paths)
        scores[name]["folder"] = str(folder).replace(str(imv_data()), "$IMV_DATA")
        print(f"[eval] {name}: PSNR {scores[name]['psnr']['mean']:.3f} SSIM {scores[name]['ssim']['mean']:.4f} "
              f"LPIPS {scores[name]['lpips']['mean']:.4f} ({time.time() - t0:.0f} s)", flush=True)
    ck = {}
    for p in sorted((imv_data() / "artifixer" / "checkpoints").glob("artifixer-*.pt")):
        ck[p.name] = sha256(p, root / "checkpoint_sha256.json")
    import torch
    timings = {p.stem: float(p.read_text()) for p in sorted((root / "logs").glob("*.seconds"))}
    result = {
        "benchmark": BENCHMARKS[json.loads((root / "scene.json").read_text())["dataset"]],
        "scene": json.loads((root / "scene.json").read_text()),
        "protocol": {"image_size": [args.width, args.height],
                     "metric_scale": json.loads((root / "scene.json").read_text()).get("metric_scale") or "MoGe-2",
                     "base": "3DGUT, upstream config apps/colmap_3dgut_sparse_mcmc, 10,000 steps",
                     "artifixer": "kv_cache, 4 steps, frames_per_block 7, local_attn_size 21, sink_size 7, "
                                  "12 covisible reference views, camera_pose_alignment mean, val_frames",
                     "artifixer3d": f"upstream run_artifixer3d, config apps/colmap_3dgut_sparse_mcmc_lpips, "
                                    f"{args.distill_steps} steps",
                     "metrics": "PSNR and SSIM of model_eval/image_metrics.py, LPIPS AlexNet of "
                                f"model_eval/lpipsPytorch (upstream), mean over the {len(idx)} test frames, 95 % "
                                "bootstrap interval of the mean (2,000 resamples)"},
        "code": {"repository": git_head(REPO), "ArtiFixer": git_head(ARTIFIXER_DIR),
                 "3DGRUT-ArtiFixer": git_head(REPO / "third_party" / "3DGRUT-ArtiFixer")},
        "checkpoints_sha256": ck,
        "hf_revision_nvidia_ArtiFixer": "4d82a1472e8cae0e7b40a96c7fdda6c35cc2f5fc",
        "container": "ghcr.io/nv-tlabs/artifixer@sha256:9c5aa877cbc2ff1be3c06d58296768b88d7ee5ac3ee5b244afc729a1f79a5d23",
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seconds": timings,
        "methods": scores,
    }
    out = Path(args.results or REPO / "real2sim2real" / "results" / f"artifixer_bench_{args.scene_id}.json")
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[eval] wrote {out}")
    return result
