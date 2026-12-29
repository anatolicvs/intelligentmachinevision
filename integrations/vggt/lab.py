"""Experiments of the VGGT lesson (own code, Apache-2.0). Each case writes one JSON file, so a stopped run continues.

    runtime    seconds and GPU memory of the backbone for 1 to 200 pictures (paper, Table 9)
    points     points on ETH3D: point head against depth head + camera head (paper, Table 3); also cameras and the unit
    inside     what the backbone does: cameras without the exchange between pictures, and matches inside the attention
    few        cameras from 3 to 20 photos: COLMAP, VGGT, VGGT + refinement, on ETH3D and Mip-NeRF 360
    trust      after few: does the confidence of the network tell good cameras from bad ones?
    chain      scenes of the pipeline: poses -> metric scale -> splat, with each poses plugin (run with the core environment)

    python -m integrations.vggt.lab points --out RUN --shard 0/4
    python -m integrations.vggt.lab report --out RUN          # integrations/vggt/results/summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from integrations.anysplat import geometry as A
from integrations.vggt import eth3d
from real2sim2real.core import frames as F
from real2sim2real.core import geometry as G

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("IMV_DATA", Path.home() / "imv_data"))
MIP360 = DATA / "real2sim2real/mipnerf360/360_v2"
MIP_SCENES = ("bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump")
FEW = (3, 5, 10, 20)


def draw(scene: str, n_all: int, n: int, k: int) -> np.ndarray:
    """k-th random choice of n photos, in random order: the first photo is the reference of VGGT."""
    seed = [sum(map(ord, scene)), n, k]
    return np.random.default_rng(seed).choice(n_all, n, replace=False)


def pose_scores(T_true: np.ndarray, T_pred: np.ndarray, found: np.ndarray) -> dict:
    """AUC over all photo pairs. A pair with a photo that the method did not place counts as a miss."""
    n = len(T_true)
    rre, rta = np.full((n, n), 180.0), np.full((n, n), 180.0)
    idx = np.flatnonzero(found)
    if len(idx) >= 2:
        r, t = A.relative_pose_errors(T_true[idx], T_pred[idx])
        i, j = np.triu_indices(len(idx), 1)
        rre[idx[i], idx[j]], rta[idx[i], idx[j]] = r, t
    up = np.triu_indices(n, 1)
    out = {f"auc{k}": A.pose_auc(rre[up], rta[up], k) for k in (5, 10, 30)}
    return out | {"placed": int(len(idx)), "median_rot_deg": float(np.median(rre[up])), "median_dir_deg": float(np.median(rta[up]))}


# ------------------------------------------------------------------------------------------------------ runtime
def runtime(out: Path, shard) -> None:
    if shard(0) and not (out / "runtime.json").exists():
        import torch
        from real2sim2real.plugins import poses_vggt as V
        model = V.load_model()
        pics = sorted((V.UPSTREAM / "examples/kitchen/images").iterdir())
        from PIL import Image
        x = np.stack([np.asarray(Image.open(p).convert("RGB").resize((518, 336))) for p in pics])
        x = torch.from_numpy(x).permute(0, 3, 1, 2).float().cuda() / 255
        rows = []
        for n in (1, 2, 4, 8, 10, 20, 50, 100, 200):
            imgs = x[torch.arange(n) % len(x)][None]
            sec, mem = [], 0
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(4):
                    torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats(), torch.cuda.synchronize()
                    t = time.perf_counter()
                    kept, start = model.aggregator(imgs)
                    torch.cuda.synchronize()
                    sec.append(time.perf_counter() - t)
                    mem = torch.cuda.max_memory_allocated()
                with torch.autocast("cuda", enabled=False):
                    t = time.perf_counter()
                    model.camera_head(kept)
                    torch.cuda.synchronize()
                    cam = time.perf_counter() - t
                    t = time.perf_counter()
                    model.depth_head(kept, images=imgs, patch_start_idx=start)
                    torch.cuda.synchronize()
                    depth = time.perf_counter() - t
            rows.append({"pictures": n, "backbone_s": float(np.median(sec[1:])), "peak_gb": mem / 1e9, "camera_head_s": cam,
                         "depth_head_s": depth})
            print(rows[-1], flush=True)
        weights = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
        (out / "runtime.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "size": [336, 518],
                                                      "weights_gb": weights, "rows": rows}, indent=1) + "\n")


# ------------------------------------------------------------------------------------------------------- points
def lift(depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray) -> np.ndarray:
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]].astype(float)
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    return cam @ T_wc[:3, :3].T + T_wc[:3, 3]


def cloud_error(pred: np.ndarray, true: np.ndarray, seed: int = 0, queries: int = 50_000) -> dict:
    """Accuracy: mean distance from a predicted point to the nearest true one. Completeness: the other way. Metres."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    pick = lambda X: X[rng.choice(len(X), min(queries, len(X)), replace=False)]  # noqa: E731
    acc = cKDTree(true).query(pick(pred), workers=8)[0]
    comp = cKDTree(pred).query(pick(true), workers=8)[0]
    return {"acc": float(acc.mean()), "comp": float(comp.mean()), "overall": float((acc.mean() + comp.mean()) / 2),
            "acc_median": float(np.median(acc)), "comp_median": float(np.median(comp))}


def load_photos(paths) -> list[np.ndarray]:
    from PIL import Image
    return [np.asarray(Image.open(p).convert("RGB")) for p in paths]


def predict(paths) -> tuple[dict, np.ndarray]:
    """VGGT on photo files. Returns the prediction and K of each depth map (OpenCV pixel centres)."""
    from real2sim2real.plugins import poses_lingbot as L
    from real2sim2real.plugins import poses_vggt as V
    photos = load_photos(paths)
    h, w = photos[0].shape[:2]
    net = V.forward(V.load_model(), V.network_images(photos))
    return net, np.stack([L.network_intrinsics(L.capture_intrinsics(*f, w, h), w, h) for f in net["fov"]])


def points(out: Path, shard, draws: int = 5) -> None:
    from real2sim2real.plugins.poses_lingbot import network_intrinsics
    for c, (scene, k) in enumerate((s, k) for s in eth3d.SCENES for k in range(draws)):
        f = out / "points" / f"{scene}_{k}.json"
        if not shard(c) or f.exists():
            continue
        t = eth3d.load(scene)
        idx = draw(scene, len(t["paths"]), 10, k)
        net, K = predict([t["paths"][i] for i in idx])
        T_true, D = F.invert_rigid(t["T_cw"][idx]), t["depth"][idx]
        w, h = load_photos([t["paths"][0]])[0].shape[1::-1]
        Kn = [network_intrinsics(t["K"][i], w, h) for i in idx]
        ok = D > 0
        true = np.stack([lift(d, k_, T) for d, k_, T in zip(D, Kn, T_true)])
        clouds = {"depth_camera": np.stack([lift(d, k_, T) for d, k_, T in zip(net["depth"], K, net["T_wc"])]),
                  "point_head": net["point_map"].astype(float)}
        res = {"scene": scene, "draw": k, "pixels": int(ok.sum()), "seconds": net["seconds"],
               "cameras": pose_scores(T_true, net["T_wc"], np.ones(10, bool)),
               "unit": {"mean_distance_predicted": float(np.linalg.norm(clouds["point_head"], axis=-1).mean()),
                        "mean_distance_predicted_valid": float(np.linalg.norm(clouds["point_head"][ok], axis=-1).mean()),
                        "mean_distance_true_m": float(np.linalg.norm(true[ok] - T_true[0, :3, 3], axis=-1).mean())}}
        for name, X in clouds.items():
            sim = G.umeyama(X[ok], true[ok])
            res[name] = cloud_error(sim.apply(X[ok]), true[ok]) | {"metres_per_unit": sim.s}
        dep = [A.depth_errors(d, p, m) for d, p, m in zip(D, net["depth"], ok) if m.any()]
        res["depth"] = {"absrel": float(np.mean([e["absrel"] for e in dep])), "delta1": float(np.mean([e["delta1"] for e in dep]))}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(res, indent=1) + "\n")
        print(f.stem, res["depth_camera"]["overall"], res["point_head"]["overall"], res["cameras"]["auc30"], flush=True)


# ------------------------------------------------------------------------------------------------------- inside
def true_matches(t: dict, i: int, j: int, Kn: list, patch: int = 14, tol: float = 0.03):
    """Patches of photo i whose surface photo j sees too. Returns patch numbers in i and positions in j, in patches."""
    D = t["depth"]
    h, w = D.shape[1:]
    v, u = np.mgrid[patch // 2:h:patch, patch // 2:w:patch]
    d = D[i][v, u].ravel()
    X = lift(D[i], Kn[i], F.invert_rigid(t["T_cw"][i][None])[0])[v, u].reshape(-1, 3)
    uv, z = F.project(Kn[j], t["T_cw"][j], X)
    a, b = np.round(uv).astype(int).T
    ok = (d > 0) & (z > 0) & (a >= 0) & (a < w) & (b >= 0) & (b < h)
    seen = np.zeros_like(ok)
    seen[ok] = np.abs(D[j][b[ok], a[ok]] - z[ok]) < tol * z[ok]
    return np.flatnonzero(seen), (uv[seen] + 0.5) / patch - 0.5


def inside(out: Path, shard, draws: int = 3) -> None:
    """(a) Cameras with and without the exchange between pictures. (b) Matches: for a patch of photo i, does the
    patch of photo j with the largest query-key product show the same surface? Counted for each global block."""
    import torch
    import torch.nn.functional as TF
    from huggingface_hub import hf_hub_download

    from integrations.vggt import mini_vggt as M
    from real2sim2real.plugins import poses_vggt as V
    from real2sim2real.plugins.poses_lingbot import network_intrinsics
    W = None
    for c, (scene, k) in enumerate((s, k) for s in eth3d.SCENES for k in range(draws)):
        f = out / "inside" / f"{scene}_{k}.json"
        if not shard(c) or f.exists():
            continue
        if W is None:
            W = M.load_weights(hf_hub_download(V.HF_REPO, "model.safetensors", revision=V.HF_REVISION))
        t = eth3d.load(scene)
        idx = draw(scene, len(t["paths"]), 10, k)
        photos = load_photos([t["paths"][i] for i in idx])
        h, w = photos[0].shape[:2]
        x = torch.from_numpy(V.network_images(photos)).permute(0, 3, 1, 2).float().cuda() / 255
        size, S = x.shape[-2:], len(x)
        gw, P = size[1] // 14, size[0] // 14 * (size[1] // 14) + M.SPECIAL
        sub = {"depth": t["depth"][idx], "T_cw": t["T_cw"][idx]}
        Kn = [network_intrinsics(t["K"][i], w, h) for i in idx]
        pairs = {(i, j): m for i in range(S) for j in range(S) if i != j and len((m := true_matches(sub, i, j, Kn))[0]) >= 20}

        def hits(q, key):  # q, key: (heads, S * P, d) -> share of right matches for each head and for the head mean
            good, total = 0, 0
            for (i, j), (src, dst) in pairs.items():
                a = q[:, i * P + M.SPECIAL:(i + 1) * P][:, src] @ key[:, j * P + M.SPECIAL:(j + 1) * P].transpose(1, 2)
                best = torch.cat([a, a.mean(0, keepdim=True)]).argmax(-1).cpu().numpy()
                off = np.stack([best % gw - dst[:, 0], best // gw - dst[:, 1]])
                good = good + (np.abs(off).max(0) <= 1.0).sum(1)
                total += len(src)
            return (good / total).tolist()
        rounds = {}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            full = M.camera_head(M.backbone(x, W, watch=lambda r, q, key: rounds.update(
                {r: hits(q[0].float(), key[0].float()) if pairs else None}))[23][:, 0].float(), W)
            cut = M.camera_head(M.backbone(x, W, mix="frame")[23][:, 0].float(), W)
            dino = TF.normalize(M.dino_tokens(x, W).float(), dim=-1)
        pad = torch.zeros(S, M.SPECIAL, dino.shape[-1], device=dino.device)
        d = torch.cat([pad, dino], 1).reshape(1, S * P, -1)
        T_true = F.invert_rigid(sub["T_cw"])

        def score(pose):
            T, _ = M.camera_from_pose(pose.double().cpu(), size)
            return pose_scores(T_true, F.invert_rigid(T.numpy()), np.ones(S, bool))
        res = {"scene": scene, "draw": k, "pairs": len(pairs), "matches": int(sum(len(m[0]) for m in pairs.values())),
               "chance": float(9 / (P - M.SPECIAL)), "cameras_by_step": [score(p) for p in full], "cameras_without_exchange": score(cut[-1]),
               "dino": hits(d, d)[-1] if pairs else None,
               "head_mean_by_round": [r[-1] if r else None for _, r in sorted(rounds.items())],
               "best_head_by_round": [max(r[:-1]) if r else None for _, r in sorted(rounds.items())]}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(res, indent=1) + "\n")
        print(f.stem, len(pairs), full[-1].shape, res["cameras_by_step"][-1]["auc30"], res["cameras_without_exchange"]["auc30"], flush=True)


# ---------------------------------------------------------------------------------------------------------- few
def mip360(scene: str) -> dict:
    """Photos and the shipped COLMAP cameras of all photos (the reference; its unit is free)."""
    import pycolmap
    rec = pycolmap.Reconstruction(str(MIP360 / scene / "sparse/0"))
    folder = MIP360 / scene / "images_4"
    if not folder.is_dir() or scene in ("bonsai", "counter", "kitchen", "room"):
        folder = MIP360 / scene / "images_2"
    files = {p.stem: p for p in folder.iterdir()}
    T, paths = [], []
    for m in sorted(rec.images.values(), key=lambda m: m.name):
        if Path(m.name).stem in files:
            pose = m.cam_from_world() if callable(m.cam_from_world) else m.cam_from_world
            T.append(np.vstack([pose.matrix(), [0, 0, 0, 1]]))
            paths.append(files[Path(m.name).stem])
    return {"scene": scene, "paths": paths, "T_cw": np.array(T)}


def photo_scene(root: Path, paths) -> "object":
    """A scene folder whose capture holds the photos in the given order."""
    from real2sim2real.core.bundle import SceneBundle
    from real2sim2real.plugins import capture
    shutil.rmtree(root, ignore_errors=True)
    b = SceneBundle(root / "scene").create(meta={"source": "integrations/vggt/lab.py"})
    (root / "photos").mkdir()
    for i, p in enumerate(paths):
        (root / "photos" / f"{i:04d}{Path(p).suffix.lower()}").symlink_to(p)
    b.capture_dir.mkdir(parents=True, exist_ok=True)
    capture.images(b.root, b.capture_dir, {"path": str(root / "photos")})
    return b


def few(out: Path, shard, draws: int = 3) -> None:
    from real2sim2real.plugins import poses_colmap, poses_vggt
    from real2sim2real.plugins.poses import read_cameras
    cases = [(d, s, n, k) for n in FEW for d, scenes in (("eth3d", eth3d.SCENES), ("mip360", MIP_SCENES)) for s in scenes for k in range(draws)]
    for c, (dataset, scene, n, k) in enumerate(cases):
        f = out / "few" / f"{dataset}_{scene}_{n}_{k}.json"
        if not shard(c) or f.exists():
            continue
        t = eth3d.load(scene) if dataset == "eth3d" else mip360(scene)
        if len(t["paths"]) < n:
            continue
        idx = draw(scene, len(t["paths"]), n, k)
        T_true = F.invert_rigid(t["T_cw"][idx])
        work = out / "work" / f.stem
        b = photo_scene(work, [t["paths"][i] for i in idx])
        res = {"dataset": dataset, "scene": scene, "photos": n, "draw": k}
        methods = {"colmap": (poses_colmap.run, {}), "vggt": (poses_vggt.run, {"refine": False, "on_doubt": "keep"}),
                   "vggt_refined": (poses_vggt.run, {"second_look": False})}
        for name, (fn, params) in methods.items():
            dest = work / name
            dest.mkdir()
            t0 = time.time()
            try:
                rep = fn(b.root, dest, params)
                cams = read_cameras(dest / "cameras.json")
                T, found = np.tile(np.eye(4), (n, 1, 1)), np.zeros(n, bool)
                T[cams["index"]], found[cams["index"]] = F.invert_rigid(cams["T_cw"]), True
                res[name] = pose_scores(T_true, T, found) | {"seconds": time.time() - t0, "focal_px": float(cams["K"][0, 0, 0])}
                if name == "vggt":
                    res[name]["agreement"] = rep["agreement"]
                if name == "vggt_refined":
                    res[name] |= {"refined": rep["refined"], "reason": rep["refinement"]["reason"]}
            except Exception as e:  # COLMAP finds no first pair: that is a result
                res[name] = pose_scores(T_true, np.tile(np.eye(4), (n, 1, 1)), np.zeros(n, bool)) | {"seconds": time.time() - t0, "error": repr(e)[:300]}
        if "K" in t:
            res["focal_px_true"] = float(t["K"][idx, 0, 0].mean())
        shutil.rmtree(work)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(res, indent=1) + "\n")
        print(f.stem, *[f"{m} {res[m]['auc30']:.2f} ({res[m]['placed']})" for m in methods], flush=True)


def trust(out: Path, shard) -> None:
    """The confidence of the network for the photo sets of `few`: does it tell good cameras from bad ones?"""
    from real2sim2real.plugins import poses_vggt as V
    for c, src in enumerate(sorted((out / "few").glob("*.json"))):
        f = out / "trust" / src.name
        if not shard(c) or f.exists():
            continue
        r = json.loads(src.read_text())
        t = eth3d.load(r["scene"]) if r["dataset"] == "eth3d" else mip360(r["scene"])
        idx = draw(r["scene"], len(t["paths"]), r["photos"], r["draw"])
        net = V.forward(V.load_model(), V.network_images(load_photos([t["paths"][i] for i in idx])))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k: r[k] for k in ("dataset", "scene", "photos", "draw")}
                                | {"auc30": r["vggt"]["auc30"], "agreement": r["vggt"]["agreement"],
                                   "confidence": float(np.median(net["conf"])),
                                   "lowest_photo_confidence": float(np.median(net["conf"].reshape(len(idx), -1), axis=1).min())}) + "\n")


# -------------------------------------------------------------------------------------------------------- chain
POSES = {"colmap": ("poses.colmap", {}), "vggt": ("poses.vggt", {"refine": False, "on_doubt": "keep"}),
         "vggt_refined": ("poses.vggt", {"on_doubt": "keep"})}


def chain(out: Path, shard, captures: int = 5) -> None:
    """The stages of the testbed through its dispatcher.

    tabletop: the synthetic table with the true cameras in metres. How far off are cameras and scale after the metric stage?
    splat:    photos of Mip-NeRF 360. How well does the splat of recon.gsplat show the photos that it did not train on?"""
    from real2sim2real.core import capture as C
    from real2sim2real.core import dispatch
    from real2sim2real.core.bundle import SceneBundle
    from real2sim2real.plugins.poses import read_cameras
    cases = [("tabletop", s, n, p) for n in (4, 6, 12, 24, 48) for s in range(captures) for p in POSES]
    cases += [("splat", s, n, p) for n in (9, 17, 33) for s in ("kitchen", "counter", "bonsai", "room", "garden") for p in POSES]
    for c, (kind, scene, n, method) in enumerate(cases):
        f = out / "chain" / f"{kind}_{scene}_{n}_{method}.json"
        if not shard(c) or f.exists():
            continue
        work = out / "work" / f.stem
        res = {"kind": kind, "scene": scene, "photos": n, "poses": method}
        truth = None
        if kind == "tabletop":
            src = SceneBundle(out / "work" / f"{f.stem}_source")
            shutil.rmtree(src.root, ignore_errors=True)
            src.create()
            dispatch.run(src, "capture.synthetic", {"seed": scene, "yaw_deg": 37.0 + 60 * scene})
            cap = C.read(src.capture_dir)
            idx = np.linspace(0, cap.n - 1, n).round().astype(int)
            paths, truth = [cap.image_paths[i] for i in idx], cap.world_from_camera()[idx]
        else:
            files = sorted((MIP360 / scene / ("images_4" if scene == "garden" else "images_2")).iterdir())
            paths = [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]
        b = photo_scene(work, paths)
        plugin, params = POSES[method]
        try:
            t0 = time.time()
            rep = dispatch.run(b, plugin, params)
            res["poses_seconds"], res["placed"] = time.time() - t0, rep["registered"]
            res["refined"], res["agreement"] = rep.get("refined"), rep.get("agreement")
            m = dispatch.run(b, "metric.mono_depth", {})
            res["metric"] = {k: m[k] for k in ("scale", "ratio_mad_rel", "support_heights_m")}
            if truth is not None:
                cams = read_cameras(b.stage_dir("metric") / "cameras.json")
                a = G.align_trajectories(F.invert_rigid(cams["T_cw"]), truth[cams["index"]])
                res |= {"scale_error": 1.0 / a.sim3.s - 1.0, "camera_rmse_mm": 1000 * a.rmse_m, "rotation_rmse_deg": a.rotation_rmse_deg}
            else:
                r = dispatch.run(b, "recon.gsplat", {"depth_weight": 0.05, "steps": 5000})
                res["splat"] = {k: r[k] for k in ("psnr_mean", "ssim_mean", "fit_seconds", "n_gaussians")}
        except Exception as e:
            logs = sorted(b.root.glob("*/*/log.txt"), key=lambda p: p.stat().st_mtime)
            res["error"] = repr(e)[:200] + (" ... " + logs[-1].read_text()[-600:] if logs else "")
        shutil.rmtree(work)
        if kind == "tabletop":
            shutil.rmtree(src.root)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(res, indent=1, default=float) + "\n")
        print(f.stem, res.get("placed"), res.get("camera_rmse_mm"), res.get("splat"), res.get("error"), flush=True)


STEPS = {"runtime": runtime, "points": points, "inside": inside, "few": few, "trust": trust, "chain": chain}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th case")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    a.out.mkdir(parents=True, exist_ok=True)
    if a.step == "report":
        from integrations.vggt import report
        report.write(a.out)
    else:
        STEPS[a.step](a.out, lambda c: c % n == i)


if __name__ == "__main__":
    main()
