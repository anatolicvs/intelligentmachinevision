"""Train a 3D Gaussian splat of one COLMAP scene with gsplat (Apache-2.0); one scene on one GPU.

Own training loop on the public gsplat 1.5.3 API: rasterization() and DefaultStrategy (densify and prune
as in Kerbl et al. 2023, arXiv 2308.04079). Settings follow the 3DGS defaults that gsplat's
examples/simple_trainer.py also uses: loss 0.8 L1 + 0.2 (1 - SSIM), SH degree 3 raised every 1000 steps,
learning rates means 1.6e-4 * scene scale (exponential decay to 1 %), scales 5e-3, quats 1e-3,
opacities 5e-2, SH0 2.5e-3, SHN 2.5e-3 / 20.
Test views: every 8th image (the Mip-NeRF 360 protocol, "llffhold 8"); the rest train.

Usage (repository root):
  python -m integrations.drone_mujoco.splat.train_splat --scene DATA/m360/garden --images images_4 \
      --steps 30000 --out RUN/garden_30k
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from integrations.drone_mujoco.splat.colmap_io import read_sparse


def ssim(x: torch.Tensor, y: torch.Tensor, win: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM of two image batches (B, 3, H, W) in [0, 1], Gaussian window (Wang et al. 2004)."""
    g = torch.exp(-((torch.arange(win, device=x.device) - win // 2) ** 2) / (2 * sigma**2))
    g = (g / g.sum()).float()
    w = (g[:, None] * g[None, :]).expand(x.shape[1], 1, win, win).contiguous()

    def f(t):
        return F.conv2d(t, w, padding=win // 2, groups=x.shape[1])

    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx**2, f(y * y) - my**2, f(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))
    return s.mean()


def psnr(x: torch.Tensor, y: torch.Tensor) -> float:
    return float(-10.0 * torch.log10(F.mse_loss(x, y)))


def load_scene(scene: Path, images: str, device: str):
    m = read_sparse(scene / "sparse" / "0")
    imgs, Ks = [], []
    for name, cid in zip(m.names, m.cam_ids):
        im = Image.open(scene / images / name).convert("RGB")
        cam = m.cameras[int(cid)]
        f = cam.width / im.width
        K = cam.K().copy()
        K[:2] /= f  # COLMAP and gsplat both put pixel centres at + 0.5, so K scales as is
        imgs.append(torch.from_numpy(np.asarray(im)).to(device))
        Ks.append(K)
    V = np.zeros((len(m.names), 4, 4))
    V[:, :3, :3], V[:, :3, 3], V[:, 3, 3] = m.R, m.t, 1.0
    return m, imgs, np.stack(Ks), V


def init_splats(points: np.ndarray, colors: np.ndarray, scene_scale: float, device: str, sh_degree: int = 3):
    from scipy.spatial import cKDTree

    pts = torch.tensor(points, dtype=torch.float32)
    d, _ = cKDTree(points).query(points, k=4)
    dist = torch.tensor(np.sqrt((d[:, 1:] ** 2).mean(axis=1)), dtype=torch.float32).clamp_min(1e-7)
    n = len(pts)
    C0 = 0.28209479177387814  # SH band 0 constant
    rgb = torch.tensor(colors, dtype=torch.float32) / 255.0
    params = {
        "means": (pts, 1.6e-4 * scene_scale),
        "scales": (torch.log(dist)[:, None].repeat(1, 3), 5e-3),
        "quats": (torch.rand(n, 4), 1e-3),
        "opacities": (torch.logit(torch.full((n,), 0.1)), 5e-2),
        "sh0": (((rgb - 0.5) / C0)[:, None, :], 2.5e-3),
        "shN": (torch.zeros(n, (sh_degree + 1) ** 2 - 1, 3), 2.5e-3 / 20),
    }
    splats = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(device)) for k, (v, _) in params.items()})
    opts = {k: torch.optim.Adam([{"params": splats[k], "lr": lr, "name": k}], eps=1e-15)
            for k, (_, lr) in params.items()}
    return splats, opts


def render(splats, V: torch.Tensor, K: torch.Tensor, w: int, h: int, sh_degree: int, mode: str = "RGB"):
    from gsplat import rasterization

    colors = torch.cat([splats["sh0"], splats["shN"]], 1)
    return rasterization(
        means=splats["means"], quats=splats["quats"], scales=torch.exp(splats["scales"]),
        opacities=torch.sigmoid(splats["opacities"]), colors=colors, viewmats=V, Ks=K, width=w, height=h,
        sh_degree=sh_degree, render_mode=mode, packed=False)


def evaluate(splats, imgs, Ks, Vs, idx, device) -> dict:
    ps, ss = [], []
    with torch.no_grad():
        for i in idx:
            gt = imgs[i].float() / 255.0
            h, w = gt.shape[:2]
            out, _, _ = render(splats, torch.tensor(Vs[i:i + 1], dtype=torch.float32, device=device),
                               torch.tensor(Ks[i:i + 1], dtype=torch.float32, device=device), w, h, 3)
            pred = out[0].clamp(0, 1)
            ps.append(psnr(pred, gt))
            ss.append(float(ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])))
    return {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)), "psnr_per_view": ps, "n_views": len(idx)}


def train(scene: Path, images: str, steps: int, out: Path, seed: int = 0, device: str = "cuda") -> dict:
    from gsplat.strategy import DefaultStrategy

    torch.manual_seed(seed)
    np.random.seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    m, imgs, Ks, Vs = load_scene(scene, images, device)
    test = [i for i in range(len(imgs)) if i % 8 == 0]
    trainset = [i for i in range(len(imgs)) if i % 8 != 0]
    C = m.centers()[trainset]
    scene_scale = float(np.linalg.norm(C - C.mean(0), axis=1).max() * 1.1)
    splats, opts = init_splats(m.points, m.colors, scene_scale, device)
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / steps))
    strategy = DefaultStrategy(verbose=False, refine_stop_iter=min(15000, int(steps * 0.5)))
    strategy.check_sanity(splats, opts)
    state = strategy.initialize_state(scene_scale=scene_scale)
    t_load = time.perf_counter() - t_load
    Kt = torch.tensor(Ks, dtype=torch.float32, device=device)
    Vt = torch.tensor(Vs, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    log = []
    for step in range(steps):
        i = int(rng.choice(trainset))
        gt = imgs[i].float() / 255.0
        h, w = gt.shape[:2]
        sh = min(step // 1000, 3)
        out_img, _, info = render(splats, Vt[i:i + 1], Kt[i:i + 1], w, h, sh)
        strategy.step_pre_backward(splats, opts, state, step, info)
        pred = out_img[0]
        loss = 0.8 * F.l1_loss(pred, gt) + 0.2 * (1.0 - ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(splats, opts, state, step, info, packed=False)
        if step % 1000 == 0 or step == steps - 1:
            log.append({"step": step, "loss": float(loss), "n_gaussians": int(len(splats["means"])),
                        "t": time.perf_counter() - t0})
            print(json.dumps(log[-1]), flush=True)
    torch.cuda.synchronize()
    t_train = time.perf_counter() - t0
    ev = evaluate(splats, imgs, Ks, Vs, test, device)
    ev_train = evaluate(splats, imgs, Ks, Vs, trainset[::8], device)
    torch.save({"splats": {k: v.detach().cpu() for k, v in splats.items()}, "scene": str(scene.name),
                "images": images}, out / "splats.pt")
    res = {
        "scene": scene.name, "images": images, "image_size": list(imgs[0].shape[:2][::-1]), "steps": steps,
        "seed": seed, "n_train": len(trainset), "n_test": len(test), "n_gaussians": int(len(splats["means"])),
        "train_s": t_train, "load_s": t_load, "it_per_s": steps / t_train,
        "test_psnr": ev["psnr"], "test_ssim": ev["ssim"], "test_psnr_per_view": ev["psnr_per_view"],
        "train_psnr_subset": ev_train["psnr"], "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "gpu": torch.cuda.get_device_name(), "scene_scale": scene_scale, "log": log,
        "file_mb": (out / "splats.pt").stat().st_size / 1e6,
    }
    (out / "result.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--images", default="images_4")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r = train(a.scene, a.images, a.steps, a.out, a.seed)
    print(f"{r['scene']}: {r['steps']} steps in {r['train_s']:.0f} s, {r['n_gaussians']} Gaussians, "
          f"test PSNR {r['test_psnr']:.2f} dB, SSIM {r['test_ssim']:.3f}")


if __name__ == "__main__":
    main()
