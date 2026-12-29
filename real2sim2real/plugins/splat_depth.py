"""Depth maps rendered from the scene splat: one consistent geometry for all views (recon.splat_depth).

A monocular metric depth network (metric.mono_depth) predicts each photo on its own, so two views of one
surface can disagree. On the Mip-NeRF 360 counter the median |log(depth / SfM depth)| is 0.056 for its depth
and 0.018 for the depth of this plugin (results/mipnerf360_counter_scene.json, sfm_log_error_median).
The splat of recon.gsplat is one 3D model fitted to all photos at once. This plugin renders its expected
depth (gsplat render_mode "ED") in every capture view, at the capture size, and writes it in the depth
layout of the metric stage (depth/Depth_NNNNNN.png, millimetres, 0 = no surface). assets.hull_visible reads it
(depth_from: "recon/recon.splat_depth").

Pixels where the accumulated opacity stays below min_alpha get 0. The report compares both depth sources
with the structure-from-motion points of the metric stage (median of |log(rendered / SfM)| over the points
that each view sees), the consistency number of this plugin.

K of cameras.json counts from the centre of the first pixel, gsplat from the image edge: 0.5 px apart. recon.gsplat adds
the 0.5 px. A splat that was trained with K as stored fits its photos without them. pixel_rule tests both on the photos.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F
from ..core.bundle import SceneBundle
from .poses import read_cameras


def load_ply(path: Path) -> dict:
    """The INRIA 3DGS PLY of recon_gsplat.save_ply as arrays (activations not applied)."""
    from plyfile import PlyData
    v = PlyData.read(str(path))["vertex"].data
    names = v.dtype.names
    rest = sorted((n for n in names if n.startswith("f_rest_")), key=lambda n: int(n.split("_")[-1]))
    n = len(v)
    k = len(rest) // 3
    return {"means": np.stack([v["x"], v["y"], v["z"]], 1), "opacities": np.asarray(v["opacity"]),
            "scales": np.stack([v[f"scale_{j}"] for j in range(3)], 1), "quats": np.stack([v[f"rot_{j}"] for j in range(4)], 1),
            "sh0": np.stack([v[f"f_dc_{j}"] for j in range(3)], 1).reshape(n, 1, 3),
            "shN": np.stack([v[c] for c in rest], 1).reshape(n, 3, k).transpose(0, 2, 1) if k else np.zeros((n, 0, 3))}


def sfm_agreement(depth_of, cams: dict, points: np.ndarray, shape: tuple[int, int], every: int = 5) -> float | None:
    """Median |log(depth / SfM depth)| in every `every`-th view, at the SfM points within 25 % of the rendered surface."""
    h, w = shape
    res = []
    for k in range(0, len(cams["index"]), every):
        D = depth_of(int(cams["index"][k]))
        if D is None:
            continue
        uv, z = F.project(cams["K"][k], cams["T_cw"][k], points)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        d = D[v[ok], u[ok]]
        r = np.log(np.maximum(d, 1e-6) / z[ok])[d > 0]
        res.append(r[np.abs(r) < np.log(1.25)])
    r = np.concatenate(res) if res else np.zeros(0)
    return float(np.median(np.abs(r))) if len(r) else None


def pixel_rule(render, views) -> tuple[str, dict]:
    """The rule of core/frames.py under which the splat fits its photos, and the mean PSNR of each rule.

    render(K, T_cw) returns an RGB image; views holds (K, T_cw, photo).
    """
    score = {rule: float(np.mean([-10 * np.log10(max(float(((render(F.convert_intrinsics(K, rule, "gsplat"), T) - photo) ** 2).mean()), 1e-12))
                                  for K, T, photo in views])) for rule in ("opencv", "gsplat")}
    return max(score, key=score.get), score         # a tie goes to the first one, the rule of cameras.json


def run(scene: Path, out: Path, params: dict) -> dict:
    import torch
    from gsplat import rasterization
    from PIL import Image
    sb = SceneBundle(scene)
    cap = C.read(sb.capture_dir)
    rdir = sb.stage_dir("recon", params.get("recon", "recon.gsplat"))
    cams = read_cameras(rdir / "cameras.json")
    g = load_ply(rdir / "splat.ply")
    dev = torch.device("cuda")
    t = {k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device=dev) for k, v in g.items()}
    colors = torch.cat([t["sh0"], t["shN"]], 1)
    deg = int(round(np.sqrt(colors.shape[1]))) - 1
    quats = t["quats"] / t["quats"].norm(dim=-1, keepdim=True)
    scales, opac = torch.exp(t["scales"]), torch.sigmoid(t["opacities"])
    min_alpha = float(params.get("min_alpha", 0.5))
    out = Path(out)
    (out / "depth").mkdir(parents=True, exist_ok=True)
    h, w = cap.height, cap.width
    gpu = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)  # noqa: E731

    def draw(K, T_cw, mode):
        return rasterization(t["means"], quats, scales, opac, colors, gpu(T_cw[None]), gpu(K[None]), w, h, sh_degree=deg,
                             packed=False, render_mode=mode)

    def photo(k):
        return gpu(np.asarray(Image.open(cap.image_paths[int(cams["index"][k])]).convert("RGB").resize((w, h)), np.float32) / 255.0)

    with torch.no_grad():
        some = np.unique(np.linspace(0, len(cams["index"]) - 1, 8).astype(int))
        rule, score = pixel_rule(lambda K, T_cw: draw(K, T_cw, "RGB")[0][0].clamp(0, 1), [(cams["K"][k], cams["T_cw"][k], photo(k)) for k in some])
        for k, i in enumerate(cams["index"]):
            img, alpha, _ = draw(F.convert_intrinsics(cams["K"][k], rule, "gsplat"), cams["T_cw"][k], "ED")
            d = img[0, ..., 0].cpu().numpy()
            d[alpha[0, ..., 0].cpu().numpy() < min_alpha] = 0.0
            mm = np.clip(np.round(d * 1000.0), 0, 65535).astype(np.uint16)
            Image.fromarray(mm).save(out / "depth" / f"Depth_{int(i) + 1:06d}.png")

    def load(folder: Path):
        def f(i):
            p = folder / f"Depth_{i + 1:06d}.png"
            return np.asarray(Image.open(p), np.float32) / 1000.0 if p.exists() else None
        return f
    pts = np.load(sb.stage_dir("metric") / "points.npz")["xyz"] if sb.selected("metric") else None
    report = {"frames": int(len(cams["index"])), "size": [w, h], "gaussians": int(len(g["means"])),
              "min_alpha": min_alpha, "recon": rdir.name, "pixel_rule": rule, "psnr_of_each_rule": score}
    if pts is not None:
        report["sfm_log_error_median"] = {
            "splat_depth": sfm_agreement(load(out / "depth"), cams, pts, (h, w)),
            "metric_depth": sfm_agreement(load(sb.stage_dir("metric") / "depth"), cams, pts, (h, w))}
    (out / "splat_depth_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report
