"""Test views of the SpAItial benchmark: both splats rendered at the 318 held-out views of camera 17.

Inputs (folder of experiments/spaitial_bench.py): test/cameras.json and test/images (gravity +Y up
world, metres), ours/<run>/recon/recon.gsplat/splat.ply with ours/<run>/metric/metric.mono_depth/
metric_transform.json, spaitial/splat_raw.npz with spaitial/cameras.json, kitchen/mesh.obj and
selection.json (dataset world to benchmark world).

Frames:
- Ours: the splat lives in the metric stage world. world_from_source of metric_transform.json (scale 1,
  the poses were metric) maps the benchmark world into it.
- Echo-3: the raw SPZ is in its own OpenCV frame. cameras.json gives input_world_from_splat, a
  similarity (scale s, rotation R, shift t) into the world of the submitted trajectory, which is
  the benchmark world. A test camera T (camera_from_world) sees the splat through T [sR | t]; the
  projection does not change when that matrix is divided by s, so the view matrix is
  [R_T R | (R_T t + t_T) / s] and rendered depth times s is metric depth.

Metrics per view, at the full test size (1440 x 1920): PSNR, SSIM (Gaussian window 11), LPIPS
(AlexNet, lpips 0.1.4). Echo-3 refines the poses it gets, so its frame can sit a little off the
dataset poses. Both methods therefore also get the same test-time pose refinement: per view, a
6-DoF correction of the view matrix, 100 Adam steps on the L1 error at half size; the splat stays
fixed. Echo-3 also refines the focal length of each photo; the variant spaitial_echo3_own_focal renders
the test views with its median focal change (own_focal). Depth: expected depth of each splat against the Embree ray-cast depth of the dataset mesh at
quarter size, on pixels where the mesh is hit within 10 m and the splat opacity is above 0.5.
Echo-3 renders a little brighter than the photos (its own exposure handling), so the "cc" numbers
repeat the refined-pose metrics after a per-image gain and bias per colour channel, for every method.

    python -m real2sim2real.experiments.spaitial_bench_eval --root $IMV_DATA/real2sim2real/bench_eyeful
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "real2sim2real" / "results" / "spaitial_bench_eyeful_kitchen.json"


def load_ply(path: Path) -> dict:
    from plyfile import PlyData
    v = PlyData.read(str(path))["vertex"].data
    n = len(v)
    rest = sorted((k for k in v.dtype.names if k.startswith("f_rest_")), key=lambda k: int(k.split("_")[-1]))
    shN = np.stack([v[k] for k in rest], 1).reshape(n, 3, -1).transpose(0, 2, 1)  # channel-major on disk
    return {"means": np.stack([v["x"], v["y"], v["z"]], 1), "scales": np.stack([v[f"scale_{j}"] for j in range(3)], 1),
            "quats": np.stack([v[f"rot_{j}"] for j in range(4)], 1), "opacities": np.asarray(v["opacity"]),
            "sh0": np.stack([v[f"f_dc_{j}"] for j in range(3)], 1)[:, None], "shN": shN,
            "sh_degree": int(round(math.sqrt(shN.shape[1] + 1))) - 1, "antialiased": False}


def sim3_matrix(js: dict) -> np.ndarray:
    """4 x 4 of a Sim3.to_json() record (scale, rotation, translation)."""
    M = np.eye(4)
    M[:3, :3] = float(js["scale"]) * np.asarray(js["rotation"], float)
    M[:3, 3] = js["translation"]
    return M


class Splat:
    def __init__(self, arrays: dict, dev):
        import torch
        t = {k: torch.as_tensor(np.asarray(arrays[k], np.float32), device=dev)
             for k in ("means", "scales", "quats", "opacities", "sh0", "shN")}
        self.means = t["means"]
        self.quats = t["quats"] / t["quats"].norm(dim=-1, keepdim=True)
        self.scales = torch.exp(t["scales"])
        self.opac = torch.sigmoid(t["opacities"])
        self.colors = torch.cat([t["sh0"], t["shN"]], 1)
        self.deg = int(arrays["sh_degree"])
        self.mode = "antialiased" if bool(arrays["antialiased"]) else "classic"
        self.n = int(self.means.shape[0])

    def render(self, viewmat, K, w: int, h: int):
        from gsplat import rasterization
        out, alpha, _ = rasterization(self.means, self.quats, self.scales, self.opac, self.colors, viewmat[None],
                                      K[None], w, h, sh_degree=self.deg, packed=False, render_mode="RGB+ED",
                                      rasterize_mode=self.mode)
        return out[0, ..., :3].clamp(0, 1), out[0, ..., 3], alpha[0, ..., 0]


def se3_exp(xi):
    """4 x 4 from a 6-vector (rotation vector, translation): Rodrigues rotation and a plain shift."""
    import torch
    w, t = xi[:3], xi[3:]
    th = w.norm() + 1e-12
    k = w / th
    Kx = torch.zeros(3, 3, device=xi.device, dtype=xi.dtype)
    Kx[0, 1], Kx[0, 2], Kx[1, 0], Kx[1, 2], Kx[2, 0], Kx[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    R = torch.eye(3, device=xi.device, dtype=xi.dtype) + torch.sin(th) * Kx + (1 - torch.cos(th)) * Kx @ Kx
    M = torch.eye(4, device=xi.device, dtype=xi.dtype)
    M[:3, :3], M[:3, 3] = R, t
    return M


def refine_pose(splat: Splat, V, K, img, steps: int = 100, lr: float = 1e-3):
    """Per-view 6-DoF correction D of the view matrix (D V), L1 at half size; returns D V."""
    import torch
    import torch.nn.functional as TF
    h, w = img.shape[1] // 2, img.shape[2] // 2
    Kh = K.clone()
    Kh[:2] *= 0.5
    gt = TF.interpolate(img[None], size=(h, w), mode="area")[0]
    xi = torch.zeros(6, device=V.device, requires_grad=True)
    opt = torch.optim.Adam([xi], lr=lr)
    for _ in range(steps):
        rgb, _, _ = splat.render(se3_exp(xi) @ V, Kh, w, h)
        loss = (rgb.permute(2, 0, 1) - gt).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return se3_exp(xi) @ V, float(xi[:3].norm() * 180 / math.pi), float(xi[3:].norm())


def mesh_depths(mesh_path: Path, world_from_dataset: np.ndarray, frames: list[dict], factor: int) -> list[np.ndarray]:
    """z-depth of the dataset mesh for each test view at 1/factor size (Embree through trimesh), NaN on a miss."""
    import trimesh
    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    mesh.apply_transform(world_from_dataset)
    caster = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    out = []
    for f in frames:
        w, h = f["width"] // factor, f["height"] // factor
        fx, fy = f["fx"] / factor, f["fy"] / factor
        cx, cy = (f["cx"] + 0.5) / factor - 0.5, (f["cy"] + 0.5) / factor - 0.5
        v, u = np.mgrid[0:h, 0:w]
        d_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1).reshape(-1, 3)
        T = np.asarray(f["camera_from_world"], float)
        Twc = np.linalg.inv(T)
        dirs = d_cam @ Twc[:3, :3].T
        orig = np.repeat(Twc[None, :3, 3], len(dirs), 0)
        loc, ray, _ = caster.intersects_location(orig, dirs, multiple_hits=False)
        z = np.full(len(dirs), np.nan)
        z[ray] = (loc - Twc[:3, 3]) @ Twc[:3, 2]  # z of the hit in the camera frame
        out.append(z.reshape(h, w))
    return out


def color_fit(x, y):
    """x moved to y by the least-squares gain and bias of each colour channel, clamped to [0, 1]."""
    import torch
    out = torch.empty_like(x)
    for c in range(x.shape[0]):
        a = torch.stack([x[c].reshape(-1), torch.ones_like(x[c].reshape(-1))], 1)
        sol = torch.linalg.lstsq(a, y[c].reshape(-1, 1)).solution
        out[c] = (x[c] * sol[0, 0] + sol[1, 0]).clamp(0, 1)
    return out


def own_focal(root: Path, cams: dict) -> dict:
    """Echo-3 refines the intrinsics of each photo it keeps. For the unseen test camera: the median
    ratio of its focal lengths to the given ones over those photos, and its principal point.

    The bundle holds landscape sensor frames (spaitial_bench.sensor_frame): sensor x is upright y,
    and the sensor principal point (cx_S, cy_S) is the upright point (w - 1 - cy_S, cx_S)."""
    given = json.loads((root / "capture" / "cameras" / "per_frame_intrinsics.json").read_text())
    rx, ry, pcx, pcy = [], [], [], []
    for f in cams["frames"]:
        i = int(f["image"][len("Image_"):len("Image_") + 6]) - 1
        rx.append(f["fx_px"] / given["fx_px"][i])
        ry.append(f["fy_px"] / given["fy_px"][i])
        pcx.append(f["cx_px"])
        pcy.append(f["cy_px"])
    w_upright = int(given["height_px"])
    return {"fx_ratio": float(np.median(ry)), "fy_ratio": float(np.median(rx)),
            "cx": float(w_upright - 1 - np.median(pcy)), "cy": float(np.median(pcx)), "frames": len(rx),
            "sensor_fx_ratio_range": [float(min(rx)), float(max(rx))]}


def train_fit(splat: Splat, views: list[tuple[np.ndarray, np.ndarray, Path]], dev) -> dict:
    """PSNR at training views (each method at its own training poses): a check of the frame and SH
    conventions, and how well each splat fits what it saw."""
    import torch
    import torch.nn.functional as TF
    from PIL import Image
    ps = []
    with torch.no_grad():
        for T, K, path in views:
            img = torch.as_tensor(np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0, device=dev)
            h, w = img.shape[:2]
            rgb, _, _ = splat.render(torch.as_tensor(T, dtype=torch.float32, device=dev),
                                     torch.as_tensor(K, dtype=torch.float32, device=dev), w, h)
            ps.append(float(-10 * torch.log10(TF.mse_loss(rgb, img).clamp_min(1e-12))))
    return _stats(ps)


def train_views(root: Path, method: str, M: np.ndarray, every: int = 4) -> list:
    """(view matrix, K, image) of every `every`-th training photo: capture poses moved by M for ours,
    the refined poses of cameras.json for Echo-3."""
    from ..core import capture as C
    out = []
    if method == "spaitial_echo3":
        cams = json.loads((root / "spaitial" / "cameras.json").read_text())
        for f in cams["frames"][::every]:
            K = np.array([[f["fx_px"], 0, f["cx_px"]], [0, f["fy_px"], f["cy_px"]], [0, 0, 1.0]])
            out.append((np.asarray(f["camera_from_splat"], float), K, root / "capture" / "images" / f["image"]))
        return out
    cap = C.read(root / "capture")
    for i in range(0, cap.n, every):
        out.append((cap.camera_from_world[i] @ M, cap.K[i], cap.image_paths[i]))
    return out


def evaluate(root: Path, tto_steps: int, depth_factor: int, max_views: int | None) -> dict:
    import lpips
    import torch
    import torch.nn.functional as TF
    from PIL import Image

    from ..plugins._ssim import ssim
    dev = torch.device("cuda")
    test = json.loads((root / "test" / "cameras.json").read_text())["frames"][:max_views]
    sel = json.loads((root / "selection.json").read_text())
    # name -> (arrays, view transform M, depth scale, intrinsics change for the test views or None)
    methods: dict[str, tuple[dict, np.ndarray, float, dict | None]] = {}
    for run in sorted((root / "ours").glob("dw*_s*")):
        ply = run / "recon" / "recon.gsplat" / "splat.ply"
        if not ply.exists():
            continue
        mt = json.loads((run / "metric" / "metric.mono_depth" / "metric_transform.json").read_text())
        W = sim3_matrix(mt["world_from_source"])
        methods[f"ours_{run.name}"] = (load_ply(ply), np.linalg.inv(W), 1.0, None)
    if (root / "spaitial" / "splat_raw.npz").exists():
        cams = json.loads((root / "spaitial" / "cameras.json").read_text())
        M = np.asarray(cams["input_alignment"]["input_world_from_splat"], float)
        s = float(np.cbrt(np.linalg.det(M[:3, :3])))
        arrays = dict(np.load(root / "spaitial" / "splat_raw.npz"))
        methods["spaitial_echo3"] = (arrays, M, s, None)
        methods["spaitial_echo3_own_focal"] = (arrays, M, s, own_focal(root, cams))
    loss_fn = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    ref = mesh_depths(root / "kitchen" / "mesh.obj", np.asarray(sel["world_from_dataset"]), test, depth_factor)
    report = {"test_views": len(test), "tto_steps": tto_steps, "depth_factor": depth_factor, "methods": {}}
    for name, (arrays, M, s, kfix) in methods.items():
        splat = Splat(arrays, dev)
        fit = train_fit(splat, train_views(root, "spaitial_echo3" if name.startswith("spaitial") else "ours", M), dev)
        print(name, "train-view PSNR", round(fit["mean"], 2), flush=True)
        rows = []
        t0 = time.time()
        for f, dref in zip(test, ref):
            T = np.asarray(f["camera_from_world"], float) @ M
            T[:3, :3] /= s  # a similarity for Echo-3: divide by its scale (see the module text)
            T[:3, 3] /= s
            V = torch.as_tensor(T, dtype=torch.float32, device=dev)
            fx, fy, cx, cy = f["fx"], f["fy"], f["cx"], f["cy"]
            if kfix is not None:
                fx, fy, cx, cy = fx * kfix["fx_ratio"], fy * kfix["fy_ratio"], kfix["cx"], kfix["cy"]
            K = torch.as_tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)
            w, h = f["width"], f["height"]
            img = torch.as_tensor(np.asarray(Image.open(root / "test" / "images" / f["image"]).convert("RGB"),
                                             np.float32) / 255.0, device=dev).permute(2, 0, 1)
            row = {"image": f["image"]}
            for tag, Vt in (("raw", V), ("tto", None)):
                if tag == "tto":
                    Vt, row["tto_rot_deg"], row["tto_shift_m"] = refine_pose(splat, V, K, img, tto_steps)
                with torch.no_grad():
                    rgb, ed, alpha = splat.render(Vt, K, w, h)
                    x = rgb.permute(2, 0, 1)
                    row[f"{tag}_psnr"] = float(-10 * torch.log10(TF.mse_loss(x, img).clamp_min(1e-12)))
                    row[f"{tag}_ssim"] = float(ssim(x[None], img[None]))
                    row[f"{tag}_lpips"] = float(loss_fn(x[None] * 2 - 1, img[None] * 2 - 1))
                    if tag == "tto":  # per-image colour fit (gain and bias per channel): exposure differences out
                        xc = color_fit(x, img)
                        row["cc_psnr"] = float(-10 * torch.log10(TF.mse_loss(xc, img).clamp_min(1e-12)))
                        row["cc_ssim"] = float(ssim(xc[None], img[None]))
                        row["cc_lpips"] = float(loss_fn(xc[None] * 2 - 1, img[None] * 2 - 1))
                    if tag == "raw":
                        hd, wd = dref.shape
                        d = TF.interpolate(ed[None, None] * s, size=(hd, wd), mode="nearest")[0, 0].cpu().numpy()
                        a = TF.interpolate(alpha[None, None], size=(hd, wd), mode="area")[0, 0].cpu().numpy()
                        ok = np.isfinite(dref) & (dref > 0.1) & (dref < 10.0) & (a > 0.5) & (d > 0)
                        rel = np.abs(d[ok] - dref[ok]) / dref[ok]
                        row["depth_absrel"] = float(rel.mean()) if ok.any() else None
                        row["depth_delta_1.05"] = float((np.maximum(d[ok] / dref[ok], dref[ok] / d[ok]) < 1.05).mean()) \
                            if ok.any() else None
                        row["depth_valid_share"] = float(ok.mean())
            rows.append(row)
        keys = [k for k in rows[0] if k != "image"]
        summary = {k: _stats([r[k] for r in rows if r.get(k) is not None]) for k in keys}
        report["methods"][name] = {"gaussians": splat.n, "sh_degree": splat.deg, "rasterize_mode": splat.mode,
                                   "train_view_psnr": fit, "test_intrinsics_change": kfix,
                                   "depth_scale": s, "eval_seconds": round(time.time() - t0, 1), "mean": summary,
                                   "per_view": rows}
        print(name, json.dumps({k: round(v["mean"], 4) for k, v in summary.items()}), flush=True)
        del splat
        torch.cuda.empty_cache()
    return report


def _stats(x: list[float]) -> dict:
    a = np.asarray(x, float)
    half = 1.96 * a.std(ddof=1) / math.sqrt(len(a)) if len(a) > 1 else float("nan")
    return {"mean": float(a.mean()), "median": float(np.median(a)), "ci95": [float(a.mean() - half), float(a.mean() + half)],
            "n": int(len(a))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--tto-steps", type=int, default=100)
    ap.add_argument("--depth-factor", type=int, default=4)
    ap.add_argument("--max-views", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    rep = evaluate(a.root, a.tto_steps, a.depth_factor, a.max_views)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    full = a.root / "eval_full.json"
    full.write_text(json.dumps(rep, indent=1) + "\n")
    slim = {**rep, "methods": {k: {kk: vv for kk, vv in v.items() if kk != "per_view"} for k, v in rep["methods"].items()}}
    a.out.write_text(json.dumps(slim, indent=1) + "\n")
    print(json.dumps({k: {m: round(s["mean"], 4) for m, s in v["mean"].items()} for k, v in slim["methods"].items()},
                     indent=1))


if __name__ == "__main__":
    main()
