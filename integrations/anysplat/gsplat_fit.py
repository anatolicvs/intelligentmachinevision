"""Per-scene 3D Gaussian splatting with gsplat 1.4.0, as the baseline of the AnySplat lesson. Own code.

Two starts, both with the true camera poses and the true K (the robot knows them in simulation):
* `depth`: points back-projected from the true depth of the context views, one Gaussian per sampled pixel,
  with the densification of gsplat `DefaultStrategy` (the 3DGS rules: clone, split, prune, opacity reset).
* `anysplat`: the Gaussians of one AnySplat forward pass, in the AnySplat world; the cameras are the true
  poses mapped into that world with the Sim(3) of the context cameras. No densification. Before the fit,
  Gaussians with opacity below 0.01 go away, and the learning rates are those of the paper's
  post-optimization (arXiv 2505.23716v2, source L400-402: 1.6e-4 position, 5e-3 scale, 1e-3 rotation,
  5e-2 opacity, 2.5e-3 colour). Two differences from the paper: the camera poses stay fixed (true poses,
  no pose learning rate), and the loss is the one below, not "MSE and SSIM" with unstated weights.

Loss: 0.8 L1 + 0.2 (1 - SSIM), one random context view per step (3DGS, Kerbl et al. 2023, eq. 7).
The fit time excludes the evaluation of the held-out views at the checkpoints.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

SH_C0 = 0.28209479177387814


def ssim_torch(x: torch.Tensor, y: torch.Tensor, win: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM of (B, 3, H, W) images, Gaussian window, 'valid' positions; differentiable."""
    g = torch.exp(-((torch.arange(win, device=x.device) - (win - 1) / 2) ** 2) / (2 * sigma**2))
    g = (g / g.sum()).float()
    k = (g[:, None] @ g[None, :]).expand(3, 1, win, win).contiguous()

    def f(z):
        return F.conv2d(z, k, groups=3)

    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx**2, f(y * y) - my**2, f(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))
    return s.mean()


def init_from_depth(images, depths, T_wc, K, max_points: int = 300_000, seed: int = 0, sh_degree: int = 3):
    """Gaussians from true depth: centre = back-projected pixel, colour = pixel, size = pixel footprint.

    Sky pixels (depth >= 100 m, the MuJoCo far plane) get no point. A test with points at 40 m for them gave
    a lower held-out PSNR after 1000 steps (18.6 against 22.7 dB on one scene): the held-out views see sky
    directions that no context view saw, and the far points leave holes there.
    """
    rng = np.random.default_rng(seed)
    pts, cols, sizes = [], [], []
    v, _, h, w = images.shape
    ys, xs = np.mgrid[0:h, 0:w]
    uv1 = np.stack([xs + 0.5, ys + 0.5, np.ones_like(xs)], -1).reshape(-1, 3).astype(np.float64)
    rays = uv1 @ np.linalg.inv(K).T
    per = max_points // v
    for i in range(v):
        d = depths[i].reshape(-1).astype(np.float64)
        ok = np.nonzero(d < 100.0)[0]
        pick = rng.choice(ok, size=min(per, len(ok)), replace=False)
        Xc = rays[pick] * d[pick, None]
        Xw = Xc @ T_wc[i][:3, :3].T + T_wc[i][:3, 3]
        pts.append(Xw)
        cols.append(images[i].reshape(3, -1).T[pick])
        sizes.append(d[pick] / K[0, 0] * math.sqrt(h * w / per))
    means = np.concatenate(pts)
    rgb = np.concatenate(cols)
    scale = np.concatenate(sizes)
    n = len(means)
    k = (sh_degree + 1) ** 2
    sh = np.zeros((n, k, 3), np.float32)
    sh[:, 0] = (rgb - 0.5) / SH_C0
    return {
        "means": means.astype(np.float32),
        "scales": np.log(np.repeat(scale[:, None], 3, 1)).astype(np.float32),
        "quats": np.tile(np.array([1.0, 0, 0, 0], np.float32), (n, 1)),
        "opacities": np.full(n, math.log(0.1 / 0.9), np.float32),
        "sh": sh,
    }


def init_from_anysplat(gaussians, min_opacity: float = 0.01):
    """Parameters from upstream Gaussians (batch 1). Upstream quaternions are x, y, z, w
    (src/model/encoder/common/gaussians.py:13); gsplat wants w, x, y, z."""
    op = gaussians.opacities[0].float()
    keep = op >= min_opacity
    q = gaussians.rotations[0][keep].float()
    return {
        "means": gaussians.means[0][keep].float().cpu().numpy(),
        "scales": torch.log(gaussians.scales[0][keep].float().clamp_min(1e-8)).cpu().numpy(),
        "quats": torch.cat([q[:, 3:4], q[:, :3]], 1).cpu().numpy(),
        "opacities": torch.logit(op[keep].clamp(1e-4, 1 - 1e-4)).cpu().numpy(),
        "sh": gaussians.harmonics[0][keep].float().permute(0, 2, 1).contiguous().cpu().numpy(),
    }


def fit(init: dict, images: torch.Tensor, T_wc: np.ndarray, K: np.ndarray, eval_fn, steps: int,
        checkpoints: list[int], densify: bool, lrs: dict | None = None, seed: int = 0,
        background=(1.0, 1.0, 1.0), batch: int = 1) -> list[dict]:
    """Optimise the Gaussians on the context views. eval_fn(render_fn) -> dict runs at each checkpoint.

    images (V, 3, H, W) cuda in [0, 1]; T_wc (V, 4, 4) camera-to-world; K (3, 3).

    `steps` and `checkpoints` count views seen (batch 1 steps). With `batch` B > 1, each step renders B different
    views, so the run makes steps / B steps; the densification iterations scale by 1 / B as well. Adam follows the
    batch rule of gsplat's simple_trainer (copy in AnySplat `src/post_opt/simple_trainer.py:410-423`):
    learning rate x sqrt(B), eps 1e-15 / sqrt(B), betas (1 - 0.1 B, 1 - 0.001 B). B <= 8 keeps beta1 >= 0.2.
    """
    if not 1 <= batch <= 8:
        raise ValueError("batch must be 1..8 (beta1 = 1 - 0.1 B)")
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    torch.manual_seed(seed)
    dev = images.device
    v, _, h, w = images.shape
    centres = T_wc[:, :3, 3]
    scene_scale = float(1.1 * np.max(np.linalg.norm(centres - centres.mean(0), axis=1)) + 1e-6)
    sh = torch.as_tensor(init["sh"], device=dev)
    k = sh.shape[1]
    sh_degree = int(round(math.sqrt(k))) - 1
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.as_tensor(init["means"], device=dev)),
        "scales": torch.nn.Parameter(torch.as_tensor(init["scales"], device=dev)),
        "quats": torch.nn.Parameter(torch.as_tensor(init["quats"], device=dev)),
        "opacities": torch.nn.Parameter(torch.as_tensor(init["opacities"], device=dev)),
        "sh0": torch.nn.Parameter(sh[:, :1].contiguous()),
        "shN": torch.nn.Parameter(sh[:, 1:].contiguous()),
    })
    lr = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
          "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    if lrs:
        lr.update(lrs)
    bsz = min(batch, v)
    n_steps = max(1, int(round(steps / bsz)))
    ckpt = {int(round(c / bsz)): c for c in checkpoints}  # step -> views seen
    opts = {n: torch.optim.Adam([p], lr=lr[n] * math.sqrt(bsz), eps=1e-15 / math.sqrt(bsz),
                                betas=(1 - bsz * (1 - 0.9), 1 - bsz * (1 - 0.999))) for n, p in params.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / n_steps))
    strategy = None
    if densify:  # gsplat defaults 500 / 15000 / 3000 / 100, in steps of one view
        strategy = DefaultStrategy(verbose=False, refine_start_iter=int(500 / bsz), refine_stop_iter=int(15000 / bsz),
                                   reset_every=int(3000 / bsz), refine_every=max(1, int(100 / bsz)))
    state = None
    if strategy is not None:
        strategy.check_sanity(params, opts)
        state = strategy.initialize_state(scene_scale=scene_scale)
    viewmats = torch.as_tensor(np.linalg.inv(T_wc), dtype=torch.float32, device=dev)
    Ks = torch.as_tensor(K, dtype=torch.float32, device=dev)[None]
    bg = torch.tensor(background, dtype=torch.float32, device=dev)[None]

    def render(vm, Kr, n_cams):
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        out, alpha, info = rasterization(
            params["means"], params["quats"] / params["quats"].norm(dim=-1, keepdim=True),
            torch.exp(params["scales"]), torch.sigmoid(params["opacities"]), colors, vm, Kr.expand(n_cams, 3, 3),
            w, h, sh_degree=sh_degree, packed=False, rasterize_mode="classic", backgrounds=bg.expand(n_cams, 3))
        return out.permute(0, 3, 1, 2), info

    def render_fn(T_eval: np.ndarray, K_eval: np.ndarray) -> torch.Tensor:
        vm = torch.as_tensor(np.linalg.inv(T_eval), dtype=torch.float32, device=dev)
        Ke = torch.as_tensor(K_eval, dtype=torch.float32, device=dev)
        Ke = Ke[None].expand(len(vm), 3, 3) if Ke.ndim == 2 else Ke
        with torch.no_grad():
            return torch.cat([render(vm[i:i + 1], Ke[i:i + 1], 1)[0] for i in range(len(vm))]).clamp(0, 1)

    hist = []
    fit_s = 0.0
    rng = np.random.default_rng(seed)
    torch.cuda.reset_peak_memory_stats(dev)
    for step in range(n_steps + 1):
        if step in ckpt:
            torch.cuda.synchronize()
            res = eval_fn(render_fn)
            res.update({"step": ckpt[step], "opt_step": step, "batch": bsz, "fit_seconds": fit_s,
                        "n_gaussians": int(params["means"].shape[0]),
                        "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 1e9})
            hist.append(res)
        if step == n_steps:
            break
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        i = np.sort(rng.choice(v, size=bsz, replace=False)) if bsz > 1 else np.array([int(rng.integers(v))])
        it = torch.as_tensor(i, device=dev)
        img, info = render(viewmats[it], Ks, bsz)
        if strategy is not None:
            strategy.step_pre_backward(params, opts, state, step, info)
        gt = images[it]
        loss = 0.8 * (img - gt).abs().mean() + 0.2 * (1.0 - ssim_torch(img, gt))
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        if strategy is not None:
            strategy.step_post_backward(params, opts, state, step, info, packed=False)
        torch.cuda.synchronize()
        fit_s += time.perf_counter() - t0
    return hist
