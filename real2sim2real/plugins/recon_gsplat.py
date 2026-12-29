"""Reconstruction stage: a 3D Gaussian splat of the scene with gsplat, in the metric +Z-up world.

The splat trains in the cameras of the metric stage, so it needs no rotation afterwards (a rotation
of a splat would also need a rotation of its spherical harmonics).

Own code, after integrations/anysplat/gsplat_fit.py (same loss and densification), with three
changes for phone captures:

1. The poses stay fixed (ARKit or the selected poses plugin). Each frame has its own K (OpenCV pixel
   centres, as in cameras.json; gsplat_intrinsics shifts it by 0.5 px for the rasterizer).
2. The start is a depth map (LiDAR, else the metric stage): one coloured Gaussian for each sampled pixel.
3. A dense depth loss: L1 of the rendered expected depth against that depth map, relative to it, on
   valid pixels. gsplat's simple_trainer only has a loss at sparse COLMAP points.

Loss: 0.8 L1 + 0.2 (1 - SSIM) (3DGS, Kerbl et al. 2023, eq. 7) + depth_weight x relative depth L1.
Every 8th frame is held out for the test numbers (the LLFF rule of the 3DGS papers).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F
from ..core.bundle import SceneBundle
from .poses import read_cameras

SH_C0 = 0.28209479177387814


def _load_frames(cap: C.Capture, idx, Ks: np.ndarray, max_side: int, depth_dir: Path | None):
    """Images of the listed frames, their depth (capture LiDAR, else the metric stage), K at the new size."""
    from PIL import Image
    s = min(1.0, max_side / max(cap.width, cap.height))
    w, h = int(round(cap.width * s)), int(round(cap.height * s))
    imgs, deps = [], []
    for i in idx:
        im = Image.open(cap.image_paths[i]).convert("RGB")
        imgs.append(np.asarray(im.resize((w, h), Image.BILINEAR) if s < 1 else im, np.float32) / 255.0)
        if cap.depth_paths:
            d = Image.fromarray(cap.depth_m(i))
        elif depth_dir is not None and (depth_dir / f"Depth_{i + 1:06d}.png").exists():
            d = Image.fromarray(np.asarray(Image.open(depth_dir / f"Depth_{i + 1:06d}.png"), np.float32) / 1000.0)
        else:
            d = None
        if d is not None:
            deps.append(np.asarray(d.resize((w, h), Image.NEAREST), np.float32))
    K = np.stack([F.scale_intrinsics(k, w / cap.width, h / cap.height) for k in Ks])
    return np.stack(imgs), (np.stack(deps) if len(deps) == len(imgs) else None), K


def gsplat_intrinsics(K: np.ndarray) -> np.ndarray:
    """K for gsplat's rasterizer from K of cameras.json: gsplat samples pixel j at j + 0.5, the testbed at j."""
    return F.convert_intrinsics(K, "opencv", "gsplat")


def init_from_depth(images, depths, T_wc, K, max_points: int, seed: int, sh_degree: int):
    rng = np.random.default_rng(seed)
    v, h, w, _ = images.shape
    per = max_points // v
    v_, u_ = np.mgrid[0:h, 0:w]
    pts, cols, sizes = [], [], []
    for i in range(v):
        d = depths[i].reshape(-1)
        ok = np.flatnonzero(d > 0)
        pick = rng.choice(ok, size=min(per, len(ok)), replace=False)
        x = (u_.reshape(-1)[pick] - K[i, 0, 2]) / K[i, 0, 0] * d[pick]
        y = (v_.reshape(-1)[pick] - K[i, 1, 2]) / K[i, 1, 1] * d[pick]
        Xc = np.stack([x, y, d[pick]], 1)
        pts.append(Xc @ T_wc[i, :3, :3].T + T_wc[i, :3, 3])
        cols.append(images[i].reshape(-1, 3)[pick])
        sizes.append(d[pick] / K[i, 0, 0] * math.sqrt(h * w / per))
    means, rgb, scale = np.concatenate(pts), np.concatenate(cols), np.concatenate(sizes)
    n = len(means)
    sh = np.zeros((n, (sh_degree + 1) ** 2, 3), np.float32)
    sh[:, 0] = (rgb - 0.5) / SH_C0
    return {"means": means.astype(np.float32), "scales": np.log(np.repeat(scale[:, None], 3, 1)).astype(np.float32),
            "quats": np.tile(np.array([1.0, 0, 0, 0], np.float32), (n, 1)),
            "opacities": np.full(n, math.log(0.1 / 0.9), np.float32), "sh": sh}


def init_from_splat(path: Path, sh_degree: int, min_opacity: float = 0.05) -> dict:
    """Start from the Gaussians of another reconstruction, for example recon.tokengs. Nearly invisible Gaussians stay out."""
    from .splat_depth import load_ply
    g = load_ply(path)
    keep = g["opacities"] > math.log(min_opacity / (1 - min_opacity))
    sh = np.zeros((int(keep.sum()), (sh_degree + 1) ** 2, 3), np.float32)
    old = np.concatenate([g["sh0"], g["shN"]], 1)[keep][:, :sh.shape[1]]
    sh[:, :old.shape[1]] = old
    return {**{k: np.ascontiguousarray(g[k][keep], np.float32) for k in ("means", "scales", "quats", "opacities")}, "sh": sh}


def save_ply(path: Path, params: dict) -> None:
    """INRIA 3DGS PLY: x y z, nx ny nz, f_dc_*, f_rest_* (channel-major), opacity, scale_*, rot_* (w x y z)."""
    from plyfile import PlyData, PlyElement
    means = params["means"]
    n = len(means)
    sh0 = params["sh0"].reshape(n, 3)
    shN = np.transpose(params["shN"], (0, 2, 1)).reshape(n, -1)  # (n, 3 * (k - 1)), channel-major
    cols = ([("x", means[:, 0]), ("y", means[:, 1]), ("z", means[:, 2])]
            + [(c, np.zeros(n, np.float32)) for c in ("nx", "ny", "nz")]
            + [(f"f_dc_{j}", sh0[:, j]) for j in range(3)]
            + [(f"f_rest_{j}", shN[:, j]) for j in range(shN.shape[1])]
            + [("opacity", params["opacities"])]
            + [(f"scale_{j}", params["scales"][:, j]) for j in range(3)]
            + [(f"rot_{j}", params["quats"][:, j]) for j in range(4)])
    arr = np.empty(n, dtype=[(name, "f4") for name, _ in cols])
    for name, val in cols:
        arr[name] = val
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))


def _mean(xs: list) -> float | None:
    return float(np.mean(xs)) if xs else None


def run(scene: Path, out: Path, params: dict) -> dict:
    import torch
    import torch.nn.functional as TF
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    from ._ssim import ssim
    sb = SceneBundle(scene)
    cap = C.read(sb.capture_dir)
    cam_stage = "metric" if sb.selected("metric") else "poses"  # train in the metric +Z-up world when it exists
    cams = read_cameras(sb.stage_dir(cam_stage) / "cameras.json")
    T_wc = F.invert_rigid(cams["T_cw"])
    depth_dir = sb.stage_dir("metric") / "depth" if sb.selected("metric") else None
    images, depths, K = _load_frames(cap, cams["index"], cams["K"], params.get("max_side", 960), depth_dir)
    v, h, w, _ = images.shape
    every = params.get("test_every", 8)  # 0: train on all frames (a benchmark with its own test views)
    test = np.arange(v) % every == 0 if every else np.zeros(v, bool)
    train = np.flatnonzero(~test)
    seed, sh_degree = params.get("seed", 0), params.get("sh_degree", 3)
    if depths is None:
        raise NotImplementedError("no depth for each frame: run a metric stage that writes depth maps first (metric.mono_depth)")
    if params.get("init_from"):  # start from the Gaussians of another step ("recon/recon.tokengs") or of a .ply file
        start = params["init_from"]
        init = init_from_splat(Path(start) if start.endswith(".ply") else sb.stage_dir(*start.split("/")) / "splat.ply", sh_degree)
    else:
        init = init_from_depth(images[train], depths[train], T_wc[train], K[train], params.get("init_points", 300_000),
                               seed, sh_degree)
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    centres = T_wc[:, :3, 3]
    scene_scale = float(1.1 * np.max(np.linalg.norm(centres - centres.mean(0), axis=1)) + 1e-6)
    sh = torch.as_tensor(init["sh"], device=dev)
    P = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.as_tensor(init["means"], device=dev)),
        "scales": torch.nn.Parameter(torch.as_tensor(init["scales"], device=dev)),
        "quats": torch.nn.Parameter(torch.as_tensor(init["quats"], device=dev)),
        "opacities": torch.nn.Parameter(torch.as_tensor(init["opacities"], device=dev)),
        "sh0": torch.nn.Parameter(sh[:, :1].contiguous()),
        "shN": torch.nn.Parameter(sh[:, 1:].contiguous()),
    })
    lr = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {n: torch.optim.Adam([p], lr=lr[n], eps=1e-15) for n, p in P.items()}
    steps = params.get("steps", 7000)
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / steps))
    strategy = DefaultStrategy(verbose=False, refine_stop_iter=min(15000, int(0.5 * steps)))
    strategy.check_sanity(P, opts)
    state = strategy.initialize_state(scene_scale=scene_scale)
    img_t = torch.as_tensor(images, device=dev).permute(0, 3, 1, 2)
    dep_t = torch.as_tensor(depths, device=dev)
    vm_t = torch.as_tensor(np.linalg.inv(T_wc), dtype=torch.float32, device=dev)
    K_t = torch.as_tensor(gsplat_intrinsics(K), dtype=torch.float32, device=dev)
    dw = params.get("depth_weight", 0.1)

    def render(i: int, deg: int):
        colors = torch.cat([P["sh0"], P["shN"]], 1)
        out_, alpha, info = rasterization(
            P["means"], P["quats"] / P["quats"].norm(dim=-1, keepdim=True), torch.exp(P["scales"]),
            torch.sigmoid(P["opacities"]), colors, vm_t[i:i + 1], K_t[i:i + 1], w, h, sh_degree=deg,
            packed=False, render_mode="RGB+ED")
        return out_[0, ..., :3].permute(2, 0, 1), out_[0, ..., 3], info

    tb = None
    if params.get("tensorboard_dir"):  # one run folder per fit: $TENSORBOARD_ROOT/real2sim2real/<run>
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(params["tensorboard_dir"])
        tb.add_text("hparams", json.dumps({k: v for k, v in params.items() if k != "tensorboard_dir"}))
    rng = np.random.default_rng(seed)
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    curve = []
    for step in range(steps):
        i = int(train[rng.integers(len(train))])
        deg = min(sh_degree, step // 1000)  # one more SH band every 1000 steps, as in simple_trainer
        rgb, ed, info = render(i, deg)
        strategy.step_pre_backward(P, opts, state, step, info)
        gt = img_t[i]
        loss = 0.8 * (rgb - gt).abs().mean() + 0.2 * (1.0 - ssim(rgb[None], gt[None]))
        d = dep_t[i]
        ok = d > 0
        if dw > 0 and ok.any():
            loss = loss + dw * ((ed[ok] - d[ok]).abs() / d[ok]).mean()
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(P, opts, state, step, info, packed=False)
        if step % 500 == 0 or step == steps - 1:
            curve.append({"step": step, "loss": float(loss.detach()), "n_gaussians": int(P["means"].shape[0])})
        if tb is not None and step % 50 == 0:
            tb.add_scalar("train/loss", float(loss.detach()), step)
            tb.add_scalar("train/n_gaussians", int(P["means"].shape[0]), step)
    torch.cuda.synchronize()
    fit_s = time.perf_counter() - t0
    # Test views: PSNR, SSIM, and the difference to the depth maps of the capture or the metric stage.
    rows = []
    with torch.no_grad():
        for i in np.flatnonzero(test):
            rgb, ed, _ = render(int(i), sh_degree)
            rgb = rgb.clamp(0, 1)
            mse = TF.mse_loss(rgb, img_t[i]).item()
            d = dep_t[int(i)]
            ok = d > 0
            rows.append({"frame": int(i), "psnr": -10 * math.log10(max(mse, 1e-12)),
                         "ssim": float(ssim(rgb[None], img_t[i][None])),
                         "depth_absrel": float(((ed[ok] - d[ok]).abs() / d[ok]).mean()) if ok.any() else None,
                         "depth_absrel_median": float(((ed[ok] - d[ok]).abs() / d[ok]).median()) if ok.any() else None})
    out = Path(out)
    host = {k: p.detach().cpu().numpy() for k, p in P.items()}
    save_ply(out / "splat.ply", host)
    (out / "cameras.json").write_text((sb.stage_dir(cam_stage) / "cameras.json").read_text())
    metrics = {"fit_seconds": fit_s, "steps": steps, "train_frames": int(len(train)), "test_frames": int(test.sum()),
               "image_size": [w, h], "n_gaussians": int(host["means"].shape[0]),
               "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 1e9, "gpu": torch.cuda.get_device_name(dev),
               "versions": {"gsplat": __import__("gsplat").__version__, "torch": torch.__version__},
               "psnr_mean": _mean([r["psnr"] for r in rows]), "ssim_mean": _mean([r["ssim"] for r in rows]),
               "depth_absrel_mean": _mean([r["depth_absrel"] for r in rows if r["depth_absrel"] is not None]),
               "per_test_frame": rows, "curve": curve, "params": params, "world": cams["world"]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    if tb is not None:
        for k in ("psnr_mean", "ssim_mean", "depth_absrel_mean"):
            if metrics[k] is not None:
                tb.add_scalar(f"test/{k}", metrics[k], steps)
        tb.close()
    return {k: metrics[k] for k in ("fit_seconds", "n_gaussians", "psnr_mean", "ssim_mean", "depth_absrel_mean", "gpu")}
