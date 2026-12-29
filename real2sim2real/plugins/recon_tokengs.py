"""Reconstruction stage with a network: TokenGS++ turns posed photos into 3D Gaussians with a frozen network.

TokenGS (NVIDIA, arXiv 2604.15239) holds 4,096 learned tokens. For each group of 16 photos it decodes the tokens into
Gaussians, so more pixels do not mean more Gaussians. Then it tunes the scene memory (the latents of its encoder for this
scene) and one opacity factor for each token, for params["steps"] steps (upstream stitch_scene). The network stays
frozen. The code runs from the submodule third_party/TokenGS.

The step writes the same files as recon.gsplat (splat.ply, cameras.json, metrics.json) in the same metric world, so every
later step can read it. recon.gsplat can also start from it: init_from: recon/recon.tokengs.

Its Gaussians live in the frame of the mean camera of the first photo group, scaled. `to_world` takes them back to metres.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F
from ..core.bundle import SceneBundle
from .poses import read_cameras
from .recon_gsplat import SH_C0, _load_frames, gsplat_intrinsics, save_ply

REPO = Path(__file__).resolve().parents[2]
WEIGHTS = "checkpoints_tokengspp/tokengspp_8v_512_l2lpips.safetensors"


def fit_size(w: int, h: int, max_side: int, patch: int = 16) -> tuple[int, int]:
    """The largest size up to max_side with about the same shape. Both sides are multiples of patch (pixels)."""
    s = min(1.0, max_side / max(w, h))
    return max(patch, int(w * s) // patch * patch), max(patch, int(h * s) // patch * patch)


def to_world(gaussians, anchor_to_world, anchor_scale: float):
    """[N,14] Gaussians of the first photo group's frame (x' = scale * inv(anchor) x) in the world of the cameras."""
    from tokengs.stitching import transform_gaussians
    A = anchor_to_world.float()
    return transform_gaussians(gaussians[None].float(), A[None, :3, :3], A[None, :3, 3], gaussians.new_tensor([1.0 / anchor_scale]).float())[0]


def ply_params(gaussians: np.ndarray, min_opacity: float = 0.005) -> dict:
    """[N,14] Gaussians (mean 3, opacity, scale 3, rotation wxyz, colour 3) as the arrays of recon_gsplat.save_ply."""
    b = gaussians[gaussians[:, 3] > min_opacity]
    a = b[:, 3].clip(1e-4, 1 - 1e-4)
    return {"means": b[:, :3], "opacities": np.log(a / (1 - a)), "scales": np.log(b[:, 4:7].clip(1e-6)), "quats": b[:, 7:11],
            "sh0": ((b[:, 11:14] - 0.5) / SH_C0)[:, None], "shN": np.zeros((len(b), 0, 3), np.float32)}


def run(scene: Path, out: Path, params: dict) -> dict:
    import torch
    sys.path.insert(0, str(REPO / "third_party/TokenGS"))
    from gsplat import rasterization
    from safetensors.torch import load_file
    from tokengs.models.tokengs import TokenGS
    from tokengs.options import config_defaults
    from tokengs.stitching import prepare_stitching_scene, stitch_scene

    from ._ssim import ssim
    sb = SceneBundle(scene)
    cap, metric = C.read(sb.capture_dir), sb.stage_dir("metric")
    cams = read_cameras(metric / "cameras.json")
    T_wc = F.invert_rigid(cams["T_cw"])
    images, depths, K = _load_frames(cap, cams["index"], cams["K"], max(cap.width, cap.height), metric / "depth")
    if depths is None:
        raise RuntimeError("TokenGS needs a rough depth for each photo to set its scale: run a metric stage first")
    n, h0, w0, _ = images.shape
    every = params.get("test_every", 8)
    test = np.arange(n) % every == 0 if every else np.zeros(n, bool)
    if (~test).sum() < 16:
        raise RuntimeError(f"TokenGS reads groups of 16 photos, and only {(~test).sum()} are not hidden")
    w, h = fit_size(w0, h0, params.get("max_side", 640))
    opt = config_defaults["stitch_tokengspp_8view"].evolve(                # the settings of tokengs/stitch.py at the shape of our photos
        img_size=(h, w), evaluating=True, use_input_supervision=False, use_ttt_for_eval=False, rgb_loss_type="l1", lambda_rgb=0.8,
        lambda_ssim=0.2, lambda_lpips=0.0, lambda_mask=0.0, lambda_visibility=0.0, lambda_opacity=0.0, deferred_bp=False, mean_of_grads="none")
    torch.manual_seed(opt.seed)
    gpu = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device="cuda")
    Kg = gsplat_intrinsics(K)
    k = gpu(np.stack([Kg[:, 0, 0], Kg[:, 1, 1], Kg[:, 0, 2], Kg[:, 1, 2]], 1))
    weights = Path(os.environ.get("TOKENGS_WEIGHTS") or Path(sys.prefix).parent / "weights" / WEIGHTS)
    model = TokenGS(opt).to("cuda").eval()
    model.load_state_dict(load_file(str(weights)), strict=True)
    pictures = gpu(images).permute(0, 3, 1, 2)
    use = torch.as_tensor(~test, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    small = prepare_stitching_scene(pictures[use], gpu(T_wc)[use], k[use], gpu(depths)[use][:, None], opt)
    with torch.autocast("cuda", torch.bfloat16):
        r = stitch_scene(model, small, steps=params.get("steps", 50))
    gaussians = to_world(r.gaussians[0], small.anchor_to_world, small.anchor_scale)
    torch.cuda.synchronize()
    fit_s, peak = time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 1e9

    p = ply_params(gaussians.cpu().numpy())
    out = Path(out)
    save_ply(out / "splat.ply", p)
    (out / "cameras.json").write_text((metric / "cameras.json").read_text())
    # Test photos: drawn from the file's own numbers, in the metric world and at the size of the capture.
    g, rows = {name: gpu(v) for name, v in p.items()}, []
    with torch.no_grad():
        for i in np.flatnonzero(test):
            img, _, _ = rasterization(g["means"], g["quats"], g["scales"].exp(), g["opacities"].sigmoid(), g["sh0"], gpu(cams["T_cw"][i:i + 1]),
                                      gpu(Kg[i:i + 1]), w0, h0, sh_degree=0)
            x = img[0].clamp(0, 1).permute(2, 0, 1)
            mse = ((x - pictures[i]) ** 2).mean().item()
            rows.append({"frame": int(i), "psnr": -10 * math.log10(max(mse, 1e-12)), "ssim": float(ssim(x[None], pictures[i][None]))})
    mean = lambda key: float(np.mean([x[key] for x in rows])) if rows else None
    metrics = {"fit_seconds": fit_s, "steps": params.get("steps", 50), "train_frames": int((~test).sum()), "test_frames": int(test.sum()),
               "network_size": [w, h], "image_size": [w0, h0], "photo_groups": len(small.chunks), "n_gaussians": len(p["means"]), "peak_mem_gb": peak,
               "gpu": torch.cuda.get_device_name(0), "psnr_mean": mean("psnr"), "ssim_mean": mean("ssim"), "per_test_frame": rows,
               "loss": r.losses, "params": params, "world": cams["world"]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    return {key: metrics[key] for key in ("fit_seconds", "n_gaussians", "psnr_mean", "ssim_mean", "peak_mem_gb", "gpu")}
