"""Gaussian splat of the MuJoCo scene with gsplat (ours): reconstruction, link labels, re-posing, edits, rendering.

  python -m imitation_learning.robosplat.splat train --what scene     # robot at rest + floor, from capture/scene.npz
  python -m imitation_learning.robosplat.splat train --what cube      # the cube alone, from capture/cube.npz

RoboSplat (Sec. IV-A) reconstructs a real scene with 3D Gaussian Splatting, aligns it to the robot base frame and
splits the robot Gaussians by link. Here the MuJoCo captures (collect.py capture) give RGB images, exact cameras,
depth and a body segmentation, so the frame alignment is exact by construction and the link split is a nearest
labelled point within a distance threshold (the paper also splits by distance to the link points, L297-303).
Re-posing applies T_link(q) T_link(q_rest)^-1 to the means and rotations of each link (paper Eq. at L314); the
spherical harmonics are not rotated, as in the released code (gaussian_util.py:503-524, transform_sh=False).
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import pins

C0 = 0.28209479177387814  # SH band-0 constant: rgb = 0.5 + C0 * dc
LINK_CUBE = 100
LINK_STATIC = -1


def rgb2sh(rgb):
    return (rgb - 0.5) / C0


def sh2rgb(sh):
    return sh * C0 + 0.5


# ---- geometry helpers -------------------------------------------------------------------------------------------
def backproject(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, stride: int = 1):
    """World points (H/stride * W/stride, 3) of a depth image (z along the optical axis) and their pixel index."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[v, u]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    pts = np.stack([x, y, z, np.ones_like(z)], -1).reshape(-1, 4) @ c2w.T
    return pts[:, :3], (v.reshape(-1), u.reshape(-1))


def voxel_down(pts: np.ndarray, size: float, *extra):
    """Keep the first point in each voxel of edge `size`."""
    key = np.floor(pts / size).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return (pts[idx], *(e[idx] for e in extra))


def quat_from_matrix(R: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) -> (..., 4) quaternion (w, x, y, z), w >= 0."""
    m = R
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    q = torch.stack([1 + t, 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                     1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]],
                    -1).clamp_min(1e-12).sqrt() / 2
    sx = torch.sign(m[..., 2, 1] - m[..., 1, 2])
    sy = torch.sign(m[..., 0, 2] - m[..., 2, 0])
    sz = torch.sign(m[..., 1, 0] - m[..., 0, 1])
    q = torch.stack([q[..., 0], q[..., 1] * torch.where(sx == 0, 1.0, sx), q[..., 2] * torch.where(sy == 0, 1.0, sy),
                     q[..., 3] * torch.where(sz == 0, 1.0, sz)], -1)
    return F.normalize(q, dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM of (B, C, H, W) images in [0, 1] with a Gaussian window (Wang et al. 2004)."""
    g = torch.exp(-(torch.arange(window, device=a.device) - window // 2) ** 2 / (2 * sigma**2))
    g = (g / g.sum()).float()
    k = (g[:, None] * g[None, :]).expand(a.shape[1], 1, window, window)

    def blur(x):
        return F.conv2d(x, k, padding=window // 2, groups=a.shape[1])
    mu_a, mu_b = blur(a), blur(b)
    s_aa, s_bb, s_ab = blur(a * a) - mu_a**2, blur(b * b) - mu_b**2, blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (s_aa + s_bb + c2))).mean()


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """PSNR in dB per image of (B, ..., 3) tensors in [0, 1]."""
    mse = ((a - b) ** 2).flatten(1).mean(1)
    return -10 * torch.log10(mse.clamp_min(1e-10))


# ---- the Gaussian set -------------------------------------------------------------------------------------------
def init_params(pts: np.ndarray, rgb: np.ndarray, sh_degree: int, device: str) -> torch.nn.ParameterDict:
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(pts, k=4)
    dist = np.sqrt((d[:, 1:] ** 2).mean(1)).clip(1e-4, 0.05)
    n = len(pts)
    sh = torch.zeros(n, (sh_degree + 1) ** 2, 3)
    sh[:, 0] = rgb2sh(torch.as_tensor(rgb, dtype=torch.float32))
    p = {"means": torch.as_tensor(pts, dtype=torch.float32),
         "scales": torch.log(torch.as_tensor(dist, dtype=torch.float32))[:, None].repeat(1, 3),
         "quats": torch.tensor([1.0, 0, 0, 0]).repeat(n, 1),
         "opacities": torch.logit(torch.full((n,), 0.1)),
         "sh0": sh[:, :1].contiguous(), "shN": sh[:, 1:].contiguous()}
    return torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(device)) for k, v in p.items()})


def render_params(p, viewmats, Ks, size: int, sh_degree: int, bg=None, depth: bool = False):
    from gsplat import rasterization
    colors = torch.cat([p["sh0"], p["shN"]], -2)
    # bg holds RGB only: in the mode "RGB+ED", gsplat 1.5.3 adds the zero depth channel itself (rendering.py, lines 615-619).
    out, alpha, info = rasterization(p["means"], F.normalize(p["quats"], dim=-1), torch.exp(p["scales"]),
                                     torch.sigmoid(p["opacities"]), colors, viewmats, Ks, size, size,
                                     sh_degree=sh_degree, packed=False, rasterize_mode="antialiased",
                                     backgrounds=bg, render_mode="RGB+ED" if depth else "RGB")
    return out, alpha, info


def train(rgb: np.ndarray, c2w: np.ndarray, K: np.ndarray, pts: np.ndarray, cols: np.ndarray, steps: int,
          batch: int, sh_degree: int, scene_scale: float, masks: np.ndarray | None = None, seed: int = 0,
          depth: np.ndarray | None = None, depth_weight: float = 0.2, log=print):
    """Optimize a Gaussian set on the views; with masks, the background is a random colour for each view.

    With depth, an L1 loss on the expected depth (relative to the true depth) joins the photometric loss. The
    floor has no texture, so colour alone leaves its Gaussians free to float, which shows as blotches in new views.
    A real scene could take the depth from an RGB-D camera (the paper's setup has two D435i, L441-463)."""
    from gsplat.strategy import DefaultStrategy
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = "cuda"
    p = init_params(pts, cols, sh_degree, dev)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3,
           "shN": 2.5e-3 / 20}
    # Batch of views: lr x sqrt(batch); Adam betas 0.9^batch and 0.999^batch keep the averaging horizon in views.
    # (gsplat's simple_trainer uses 1 - batch (1 - beta), its first-order form: negative beyond batch 10.)
    bscale = math.sqrt(batch)
    opts = {k: torch.optim.Adam([{"params": p[k], "lr": lrs[k] * bscale, "name": k}], eps=1e-15 / bscale,
                                betas=(0.9 ** batch, 0.999 ** batch))
            for k in p}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / steps))
    strat = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(steps * 0.6), reset_every=3000,
                            refine_every=100, verbose=False)
    strat.check_sanity(p, opts)
    state = strat.initialize_state(scene_scale=scene_scale)
    img = torch.as_tensor(rgb, device=dev).float() / 255.0
    msk = None if masks is None else torch.as_tensor(masks, device=dev).float()[..., None]
    dep = None if depth is None else torch.as_tensor(depth, device=dev).float()[..., None]
    vms = torch.linalg.inv(torch.as_tensor(c2w, dtype=torch.float32, device=dev))
    Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)
    size = rgb.shape[1]
    t0 = time.time()
    for step in range(steps):
        idx = torch.as_tensor(rng.choice(len(rgb), batch, replace=False), device=dev)
        deg = min(sh_degree, step // 1000)
        bg = torch.rand(batch, 3, device=dev) if msk is not None else None
        out, _, info = render_params(p, vms[idx], Kt[None].expand(batch, 3, 3), size, deg, bg, depth=dep is not None)
        if dep is not None:
            out, ed = out[..., :3], out[..., 3:]
        gt = img[idx]
        if msk is not None:
            gt = gt * msk[idx] + bg[:, None, None, :] * (1 - msk[idx])
        strat.step_pre_backward(p, opts, state, step, info)
        loss = 0.8 * (out - gt).abs().mean() + 0.2 * (1 - ssim(out.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)))
        if dep is not None:
            w = msk[idx] if msk is not None else torch.ones_like(dep[idx])
            loss = loss + depth_weight * ((ed - dep[idx]).abs() / dep[idx].clamp_min(1e-3) * w).sum() / w.sum()
        loss.backward()
        strat.step_post_backward(p, opts, state, step, info, packed=False)
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            log(f"[splat] step {step} loss {loss.item():.4f} gaussians {len(p['means'])} "
                f"{time.time() - t0:.0f} s mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    return p, {"seconds": time.time() - t0, "gaussians": len(p["means"]),
               "max_mem_gib": torch.cuda.max_memory_allocated() / 2**30}


@torch.no_grad()
def evaluate_views(p, rgb, c2w, K, sh_degree: int, masks=None, lpips_net=None, chunk: int = 16) -> dict:
    """PSNR and LPIPS of the splat against the views (with masks: background white in both)."""
    dev = "cuda"
    vms = torch.linalg.inv(torch.as_tensor(c2w, dtype=torch.float32, device=dev))
    Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)
    ps, lp = [], []
    for s in range(0, len(rgb), chunk):
        n = min(chunk, len(rgb) - s)
        bg = torch.ones(n, 3, device=dev) if masks is not None else None
        out, _, _ = render_params(p, vms[s:s + n], Kt[None].expand(n, 3, 3), rgb.shape[1], sh_degree, bg)
        gt = torch.as_tensor(rgb[s:s + n], device=dev).float() / 255.0
        if masks is not None:
            m = torch.as_tensor(masks[s:s + n], device=dev).float()[..., None]
            gt = gt * m + (1 - m)
        out = out.clamp(0, 1)
        ps.append(psnr(out, gt))
        if lpips_net is not None:
            lp.append(lpips_net(out.permute(0, 3, 1, 2) * 2 - 1, gt.permute(0, 3, 1, 2) * 2 - 1).flatten())
    ps = torch.cat(ps).cpu().numpy()
    res = {"psnr_mean": float(ps.mean()), "psnr_min": float(ps.min()), "views": len(ps)}
    if lp:
        lp = torch.cat(lp).cpu().numpy()
        res.update({"lpips_mean": float(lp.mean()), "lpips_max": float(lp.max())})
    return res


def lpips_model():
    import lpips
    return lpips.LPIPS(net="alex", verbose=False).cuda().eval()


# ---- reconstruction commands --------------------------------------------------------------------------------------
def scene_points(cap: dict, views: np.ndarray):
    """Labelled points of the scene captures: link index 0..7 for robot bodies, -1 for the floor."""
    body_ids = [int(b) for b in cap["body_ids"]]
    lut = {b: i for i, b in enumerate(body_ids)}
    P, C, L = [], [], []
    for i in views:
        pts, (v, u) = backproject(cap["depth"][i], cap["K"], cap["c2w"][i], stride=2)
        seg = cap["seg"][i][v, u]
        keep = seg >= 0
        P.append(pts[keep])
        C.append(cap["rgb"][i][v, u][keep] / 255.0)
        L.append(np.array([lut.get(int(s), LINK_STATIC) for s in seg[keep]]))
    return np.concatenate(P), np.concatenate(C), np.concatenate(L)


def cmd_train(args) -> int:
    torch.backends.cudnn.benchmark = True
    out_dir = pins.path("splat")
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = dict(np.load(pins.path("capture", f"{args.what}.npz")))
    n = len(cap["rgb"])
    test = np.arange(n) % pins.CAPTURE_HOLDOUT_EVERY == 0
    tr, te = np.where(~test)[0], np.where(test)[0]
    Kc = cap["K"]
    if args.what == "scene":
        pts, cols, lab = scene_points(cap, tr)
        r = np.linalg.norm(pts[:, :2] - np.array([0.15, 0.0]), axis=1)
        robot = lab >= 0
        near = (~robot) & (r < 0.6)
        far = (~robot) & (r >= 0.6)
        parts = [voxel_down(pts[robot], 0.002, cols[robot]), voxel_down(pts[near], 0.006, cols[near]),
                 voxel_down(pts[far], 0.03, cols[far])]
        ip = np.concatenate([q[0] for q in parts])
        ic = np.concatenate([q[1] for q in parts])
        masks, scale = None, 1.0
    else:
        P, C = [], []
        for i in tr:
            pts, (v, u) = backproject(cap["depth"][i], Kc, cap["c2w"][i], stride=1)
            m = cap["mask"][i][v, u]
            P.append(pts[m])
            C.append(cap["rgb"][i][v, u][m] / 255.0)
        ip, ic = voxel_down(np.concatenate(P), 0.0008, np.concatenate(C))
        masks, scale = cap["mask"], 0.05
    print(f"[splat] {args.what}: {len(tr)} train views, {len(te)} test views, {len(ip)} initial points")
    p, facts = train(cap["rgb"][tr], cap["c2w"][tr], Kc, ip, ic, args.steps, args.batch, args.sh_degree, scale,
                     None if masks is None else masks[tr], seed=args.seed,
                     depth=cap["depth"][tr] if args.depth_weight > 0 else None, depth_weight=args.depth_weight)
    net = lpips_model()
    facts["test"] = evaluate_views(p, cap["rgb"][te], cap["c2w"][te], Kc, args.sh_degree,
                                   None if masks is None else masks[te], net)
    facts["train"] = evaluate_views(p, cap["rgb"][tr[:32]], cap["c2w"][tr[:32]], Kc, args.sh_degree,
                                    None if masks is None else masks[tr[:32]], net)
    g = {k: v.detach().cpu() for k, v in p.items()}
    if args.what == "scene":
        from scipy.spatial import cKDTree
        apts, _, alab = scene_points(cap, np.arange(n))
        d, j = cKDTree(apts).query(g["means"].numpy(), k=1)
        label = alab[j]
        # Far floor points are sparse in the captures: the threshold grows with the distance from the robot.
        r = np.linalg.norm(g["means"][:, :2].numpy() - np.array([0.15, 0.0]), axis=1)
        keep = (d < args.label_dist * (1 + 2 * r)) & (g["means"][:, 2].numpy() > -0.02)
        facts["dropped_far_from_surface"] = int((~keep).sum())
        g = {k: v[torch.as_tensor(keep)] for k, v in g.items()}
        g["label"] = torch.as_tensor(label[keep], dtype=torch.int64)
        g["bodies_rest"] = torch.as_tensor(cap["bodies_rest"], dtype=torch.float64)
        facts["per_label"] = {int(k): int((g["label"] == k).sum()) for k in torch.unique(g["label"])}
    else:
        T = np.linalg.inv(cap["cube_pose"])  # to the cube frame
        Tt = torch.as_tensor(T, dtype=torch.float32)
        g["means"] = g["means"] @ Tt[:3, :3].T + Tt[:3, 3]
        g["quats"] = quat_mul(quat_from_matrix(Tt[:3, :3])[None], F.normalize(g["quats"], dim=-1))
        g["label"] = torch.full((len(g["means"]),), LINK_CUBE, dtype=torch.int64)
    g["sh_degree"] = args.sh_degree
    torch.save(g, out_dir / f"{args.what}.pt")
    facts.update({"what": args.what, "steps": args.steps, "batch": args.batch, "sh_degree": args.sh_degree,
                  "depth_weight": args.depth_weight,
                  "gpu": torch.cuda.get_device_name(0), "kept_gaussians": len(g["means"])})
    (out_dir / f"{args.what}.json").write_text(json.dumps(facts, indent=1) + "\n")
    print(f"[splat] {args.what}: test PSNR {facts['test']['psnr_mean']:.2f} dB LPIPS "
          f"{facts['test'].get('lpips_mean', float('nan')):.4f}, {facts['kept_gaussians']} Gaussians, "
          f"{facts['seconds']:.0f} s")
    return 0


# ---- the composed, re-posed, edited scene --------------------------------------------------------------------------
class Scene:
    """Static floor + robot links + cube as one Gaussian set on the GPU, with re-posing and edits."""

    def __init__(self, device: str = "cuda"):
        s = torch.load(pins.path("splat", "scene.pt"))
        c = torch.load(pins.path("splat", "cube.pt"))
        self.sh_degree = int(s["sh_degree"])
        self.dev = device
        keys = ("means", "quats", "scales", "opacities", "sh0", "shN", "label")
        self.g = {k: torch.cat([s[k], c[k]]).to(device) for k in keys}
        self.g["quats"] = F.normalize(self.g["quats"], dim=-1)
        self.rest_inv = torch.linalg.inv(s["bodies_rest"]).float().to(device)  # (8, 4, 4)
        self.n_links = self.rest_inv.shape[0]
        self.floor_mask = self.g["label"] == LINK_STATIC

    def poses(self, bodies: torch.Tensor, cube: torch.Tensor):
        """Means and quats (F, N, 3/4) for body poses (F, 8, 4, 4) and cube poses (F, 4, 4) in the world."""
        g = self.g
        Fn = bodies.shape[0]
        lab = g["label"]
        # One transform per (frame, Gaussian): identity for the static set, link delta for links, cube pose for cube.
        T = torch.eye(4, device=self.dev).repeat(Fn, self.n_links + 2, 1, 1)
        T[:, :self.n_links] = bodies.float() @ self.rest_inv[None]
        T[:, self.n_links + 1] = cube.float()
        idx = torch.where(lab == LINK_CUBE, self.n_links + 1, torch.where(lab < 0, self.n_links, lab))
        Tg = T[:, idx]                                         # (F, N, 4, 4)
        means = (Tg[..., :3, :3] @ g["means"][None, :, :, None])[..., 0] + Tg[..., :3, 3]
        qT = quat_from_matrix(T[..., :3, :3])[:, idx]
        quats = quat_mul(qT, g["quats"][None].expand(Fn, -1, -1))
        return means, quats

    def set_table_bank(self, textures: list[np.ndarray]) -> None:
        """Textured planes for the appearance edit (RoboSplat augment_util.py:23-71): geometry once, colours per
        texture."""
        tp = pins.TABLE_PLANE
        xs = np.arange(tp["x"][0], tp["x"][1], tp["spacing"])
        ys = np.arange(tp["y"][0], tp["y"][1], tp["spacing"])
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        n = X.size
        self.table = {"means": torch.as_tensor(np.stack([X.ravel(), Y.ravel(), np.zeros(n)], -1),
                                               dtype=torch.float32, device=self.dev),
                      "scales": torch.tensor([tp["spacing"] * 0.7] * 2 + [1e-4], device=self.dev).expand(n, 3)}
        bank = []
        for tex in textures:
            h, w = tex.shape[:2]
            u = ((X - tp["x"][0]) / (tp["x"][1] - tp["x"][0]) * (h - 1)).round().astype(int)
            v = ((Y - tp["y"][0]) / (tp["y"][1] - tp["y"][0]) * (w - 1)).round().astype(int)
            bank.append(torch.as_tensor(tex[u, v].reshape(-1, 3) / 255.0, dtype=torch.float32))
        self.table_bank = torch.stack(bank).to(self.dev)  # (K, n, 3)

    def render(self, bodies, cube, cams: list[list[dict]], size: int, light=None, table_idx=None,
               bg=(0.0, 0.0, 0.0)) -> torch.Tensor:
        """Images (F, C, size, size, 3) in [0, 1].

        cams[f][c]: look-at spec of camera c in frame f. light: (scale (F, 3), offset (F, 3), torch generator of the
        per-Gaussian noise) or None (RoboSplat augment_util.py:73-87, on the band-0 colour only). table_idx: texture index per frame,
        which replaces the static floor Gaussians by the textured plane, or None.
        """
        from gsplat import rasterization

        from .cameras import intrinsics, lookat_frame
        bodies = torch.as_tensor(bodies, device=self.dev)
        cube = torch.as_tensor(cube, device=self.dev)
        means, quats = self.poses(bodies, cube)
        g = self.g
        Fn, N = means.shape[:2]
        scales = torch.exp(g["scales"])[None].expand(Fn, N, 3)
        opac = torch.sigmoid(g["opacities"])[None].expand(Fn, N)
        sh0 = g["sh0"][None].expand(Fn, N, 1, 3)
        shN = g["shN"][None].expand(Fn, N, -1, 3)
        if table_idx is not None:  # the plane replaces the floor: drop the static Gaussians
            keep = ~self.floor_mask
            means, quats, scales, opac, sh0, shN = (x[:, keep] for x in (means, quats, scales, opac, sh0, shN))
            n = self.table["means"].shape[0]
            rgb = self.table_bank[torch.as_tensor(table_idx, device=self.dev)]
            means = torch.cat([means, self.table["means"][None].expand(Fn, n, 3)], 1)
            quats = torch.cat([quats, torch.tensor([1.0, 0, 0, 0], device=self.dev).expand(Fn, n, 4)], 1)
            scales = torch.cat([scales, self.table["scales"][None].expand(Fn, n, 3)], 1)
            opac = torch.cat([opac, torch.ones(Fn, n, device=self.dev)], 1)
            sh0 = torch.cat([sh0, rgb2sh(rgb)[:, :, None]], 1)
            shN = torch.cat([shN, torch.zeros(Fn, n, shN.shape[2], 3, device=self.dev)], 1)
        if light is not None:
            scale, offset, gen = light
            noise = torch.randn(sh0.shape, generator=gen, device=self.dev) * pins.LIGHT_NOISE_STD
            rgb = (sh2rgb(sh0) * scale[:, None, None, :]).clamp(0, 1)
            rgb = (rgb + offset[:, None, None, :]).clamp(0, 1)
            rgb = (rgb + noise).clamp(0, 1)
            sh0 = rgb2sh(rgb)
        colors = torch.cat([sh0, shN], -2)
        C = len(cams[0])
        c2w = np.stack([[lookat_frame(**c) for c in row] for row in cams])
        vm = torch.linalg.inv(torch.as_tensor(c2w, dtype=torch.float32, device=self.dev))
        K = torch.as_tensor(intrinsics(pins.FOVY, size), dtype=torch.float32, device=self.dev)
        out, _, _ = rasterization(means, quats, scales, opac, colors, vm, K.expand(Fn, C, 3, 3), size, size,
                                  sh_degree=self.sh_degree, packed=False, rasterize_mode="antialiased",
                                  backgrounds=torch.tensor(bg, dtype=torch.float32, device=self.dev).expand(Fn, C, 3))
        return out.clamp(0, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--what", choices=("scene", "cube"), required=True)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--sh-degree", type=int, default=3)
    p.add_argument("--label-dist", type=float, default=0.01, help="m (x (1 + 2 r), r in m from the robot): drop a Gaussian farther from every surface")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth-weight", type=float, default=0.2, help="0: colour only, as RoboSplat")
    a = ap.parse_args()
    return {"train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
