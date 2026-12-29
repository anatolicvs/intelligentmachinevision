"""ReCoSplat on MuJoCo streams with exact ground truth: three input modes against the number of views.

For each scene file, each N and each mode the script writes one row: pose errors, focal error, depth error, scores of
held-out views, time, GPU memory and cache size. It runs in the ReCoSplat environment.

    python -m perception.recosplat.experiment --scenes DIR --out DIR --n-views 8 16 32 64 --shard 0 --num-shards 4

Held-out scores come in two forms. "known": the camera pose of the picture is known and the Sim(3) of the stream maps
it into the world of the model. This is the case of a robot with a calibrated camera. "refined": the pose then takes
100 photometric steps on the target picture, as the paper does for every mode without poses. The held-out cameras
have the true focal length in every mode, as in the upstream evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from integrations.anysplat import metrics as M
from perception.recosplat import upstream as U
from perception.recosplat import views as V


def run_one(encoder, lp, views: V.Views, n: int, mode: str, device) -> tuple[dict, torch.Tensor, list[int]]:
    pool, held = V.split(len(views.rgb))
    ctx, held = V.pick(pool, n), V.held_out_sample(held)
    U.set_mode(encoder, mode)
    posed = mode == "posed_calibrated"
    K_in = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]]) if mode == "unposed_uncalibrated" else views.K
    r = U.run_stream(encoder, V.to_tensor(views.rgb[ctx], device), K_in, views.T_wc[ctx] if posed else None)
    T_true = views.T_wc[ctx]
    row = {"model": "recosplat", "mode": mode, "scene": views.name, "path": views.path, "texture": views.texture,
           "seed": views.seed, "n_views": n, **V.pose_scores(T_true, r.T_wc)}
    f = r.focal / np.array([views.K[0, 0], views.K[1, 1]]) - 1
    row["focal_err"] = float(f.mean())
    if posed:
        s = r.scale
        T_tgt = np.linalg.inv(T_true[0]) @ views.T_wc[held]
        T_tgt[:, :3, 3] *= s
    else:
        s, T_tgt = V.map_targets(T_true, r.T_wc, views.T_wc[held])
    row |= V.depth_scores(views.depth[ctx], r.depth, 1 / s)
    scene = U.prune(r.gaussians)
    K_t = torch.tensor(views.K, dtype=torch.float32, device=device)
    gt = V.to_tensor(views.rgb[held], device)
    row |= V.held_out_scores(lambda T: U.render(scene, T, K_t)[0], T_tgt, gt, lp, refine=not posed)
    if mode == "unposed_uncalibrated":  # the same views with the mean predicted focal length
        K_p = K_t.clone()
        K_p[0, 0], K_p[1, 1] = (float(x) for x in r.focal.mean(0))
        own = V.held_out_scores(lambda T: U.render(scene, T, K_p)[0], T_tgt, gt, lp, refine=False)
        row["known_psnr_predicted_focal"] = own["known_psnr"]
    row |= {"gaussians": len(scene["means"]), "pixels": n * U.SIDE**2, "seconds": r.seconds,
            "peak_gb": r.peak_bytes / 1e9, "cache_used_mb": r.cache_used_bytes[-1] / 1e6}
    with torch.no_grad():
        img = U.render(scene, torch.tensor(T_tgt[:4], dtype=torch.float32, device=device), K_t)[0].clamp(0, 1)
    return row, img, held


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", type=Path, nargs="+", required=True)
    ap.add_argument("--pattern", nargs="+", default=["*_s*"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-views", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--modes", nargs="+", default=list(U.MODES), choices=U.MODES)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = sorted(f for d in a.scenes for p in a.pattern for f in d.glob(p + ".npz") if "_pp" not in f.stem)
    files = files[a.shard::a.num_shards][: a.limit or None]
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    encoder, lp = U.load_model(device), M.Lpips(device)
    U.run_stream(encoder, torch.rand(16, 3, U.SIDE, U.SIDE, device=device), np.diag([1.0, 1.0, 1.0]),
                 np.stack([np.eye(4)] * 16) + np.arange(16)[:, None, None] * np.eye(4, k=3))  # warm-up
    rows = []
    for f in files:
        views = V.load_views(f)
        for n in a.n_views:
            if n > len(V.split(len(views.rgb))[0]):
                continue
            for mode in a.modes:
                row, img, held = run_one(encoder, lp, views, n, mode, device)
                row["gpu"] = torch.cuda.get_device_name(device)
                rows.append(row)
                print(json.dumps({k: row[k] for k in ("scene", "n_views", "mode", "rot_err_deg", "known_psnr")}
                                 | {"refined_psnr": row.get("refined_psnr")}), flush=True)
                if views.seed == 0:
                    np.savez_compressed(a.out / f"img_{views.name}_n{n}_{mode}.npz", held=held[:4],
                                        pred=(img[:4].cpu().numpy() * 255).round().astype(np.uint8),
                                        gt=(views.rgb[held[:4]] * 255).round().astype(np.uint8))
                torch.cuda.empty_cache()
        (a.out / f"rows_{a.shard}.json").write_text(json.dumps(rows, indent=1))
    print(f"shard {a.shard}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
