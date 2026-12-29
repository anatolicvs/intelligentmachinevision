"""Compare the Isaac Sim renders of export.isaac_usd with a gsplat render of the same splat and camera.

Runs in the gsplat environment on a GPU (real2sim2real/envs/gsplat.sh):

    $IMV_DATA/real2sim2real/envs/gsplat/bin/python -m real2sim2real.tools.isaac_usd_compare \
        --scene $IMV_DATA/real2sim2real/scenes/kitchen_vggt --isaac-out RUN_DIR --result real2sim2real/results/isaac_usd_kitchen.json

For each held-out camera of cameras.json it renders the reference with gsplat (EWA splatting of the same
Gaussians, SH degree of the file), reads RUN_DIR/<variant>/<camera>.png from Isaac Sim, and reports the PSNR
of Isaac against gsplat and of both against the photo. It merges RUN_DIR/isaac_<variant>.json into the result.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from real2sim2real.core import gaussian_data as GD
from real2sim2real.core.bundle import SceneBundle
from real2sim2real.core.registry import REPO_DIR


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return -10.0 * math.log10(max(mse, 1e-12))


def render_gsplat(g: GD.GaussianData, K: np.ndarray, T_cw: np.ndarray, w: int, h: int, pixel_centre: float = 0.0) -> np.ndarray:
    """`pixel_centre` is the K coordinate of the centre of pixel 0 (export_isaac.usd_camera_params). gsplat needs 0.5."""
    import torch
    from gsplat import rasterization
    K = K + (0.5 - pixel_centre) * np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]])
    dev = torch.device("cuda")
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)  # noqa: E731
    rgb, _, _ = rasterization(t(g.means), t(g.unit_quats()), t(g.scales()), t(g.opacities()), t(g.sh),
                              t(T_cw[None]), t(K[None]), w, h, sh_degree=g.sh_degree, packed=False)
    return rgb[0].clamp(0, 1).cpu().numpy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--isaac-out", required=True, type=Path)
    ap.add_argument("--result", required=True, type=Path)
    ap.add_argument("--plugin", default="export.isaac_usd")
    ap.add_argument("--export-only", action="store_true", help="write the export summary only (no GPU, no Isaac run)")
    args = ap.parse_args(argv)
    sb = SceneBundle(args.scene)
    export_dir = sb.stage_dir("export", args.plugin)
    info = json.loads((export_dir / "isaac_usd.json").read_text())
    commit = subprocess.run(["git", "-C", str(REPO_DIR), "rev-parse", "--short=12", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    if args.export_only:
        result = {"kind": "isaac_usd_export", "scene": args.scene.name, "commit": commit,
                  "plugin": args.plugin, "source_splat": info["source_splat"], "splat_files": info["splats"],
                  "objects": info["objects"], "cameras": [c["name"] for c in info["cameras"]],
                  "world": info["world"], "units": info["units"]}
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result["splat_files"], indent=1))
        return 0
    from PIL import Image
    g = GD.load(args.scene / info["source_splat"])
    cams = json.loads((export_dir / "simulation_isaac_usd" / "cameras.json").read_text())["cameras"]
    ref_dir = args.isaac_out / "gsplat"
    ref_dir.mkdir(parents=True, exist_ok=True)
    variants = sorted(p.stem.removeprefix("isaac_") for p in args.isaac_out.glob("isaac_*.json"))
    rows = []
    for c in cams:
        K, T_cw = np.array(c["K"]), np.array(c["camera_from_world_opencv"])
        ref = render_gsplat(g, K, T_cw, c["width"], c["height"], info.get("pixel_centre", 0.5))  # an export without the field used 0.5
        Image.fromarray((ref * 255 + 0.5).astype(np.uint8)).save(ref_dir / f"{c['name']}.png")
        photo_path = sb.capture_dir / "images" / c["image"]
        photo = np.asarray(Image.open(photo_path).convert("RGB").resize((c["width"], c["height"]), Image.BILINEAR),
                           np.float64) / 255.0 if photo_path.exists() else None
        row = {"camera": c["name"], "frame": c["frame"], "size": [c["width"], c["height"]],
               "psnr_gsplat_vs_photo": psnr(ref, photo) if photo is not None else None}
        for v in variants:
            png = args.isaac_out / v / f"{c['name']}.png"
            if not png.exists():
                row[f"psnr_{v}_vs_gsplat"] = None
                continue
            img = np.asarray(Image.open(png).convert("RGB"), np.float64) / 255.0
            if img.shape[:2] != ref.shape[:2]:
                row[f"psnr_{v}_vs_gsplat"] = None
                row[f"shape_{v}"] = list(img.shape)
                continue
            row[f"psnr_{v}_vs_gsplat"] = psnr(img, ref)
            row[f"psnr_{v}_vs_photo"] = psnr(img, photo) if photo is not None else None
            row[f"mean_abs_diff_{v}_vs_gsplat"] = float(np.mean(np.abs(img - ref)))
        rows.append(row)
    isaac = {v: json.loads((args.isaac_out / f"isaac_{v}.json").read_text()) for v in variants}
    for rec in isaac.values():
        rec.pop("traceback", None)
    mean = lambda key: (float(np.mean([r[key] for r in rows if r.get(key) is not None]))  # noqa: E731
                        if any(r.get(key) is not None for r in rows) else None)
    import gsplat
    import torch
    result = {"kind": "isaac_usd_check", "scene": args.scene.name, "commit": commit,
              "job": os.environ.get("SLURM_JOB_ID", ""), "image": os.environ.get("CHECK_IMAGE", ""),
              "gpu": torch.cuda.get_device_name(0), "gsplat": gsplat.__version__,
              "gaussians": g.n, "sh_degree": g.sh_degree, "splat_files": info["splats"],
              "objects": info["objects"], "cameras": rows,
              "summary": {**{f"psnr_{v}_vs_gsplat_mean": mean(f"psnr_{v}_vs_gsplat") for v in variants},
                          **{f"psnr_{v}_vs_photo_mean": mean(f"psnr_{v}_vs_photo") for v in variants},
                          "psnr_gsplat_vs_photo_mean": mean("psnr_gsplat_vs_photo")},
              "isaac": isaac}
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
