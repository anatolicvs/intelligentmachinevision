"""AnySplat on the same streams, pictures and scores as experiment.py. Runs in the environment of integrations/anysplat.

    $IMV_DATA/anysplat/venv/bin/python -m perception.recosplat.anysplat_compare --scenes DIR --out DIR

AnySplat is the offline reference without poses and without K: it sees all N views at once, at 448 x 448 pixels. Its
renders are 448 x 448 too. Each 2 x 2 block becomes one pixel before the scores, so both models face the same
224 x 224 pictures. The loader and the renderer are those of integrations/anysplat/upstream.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from integrations.anysplat import metrics as M
from integrations.anysplat import upstream as A
from perception.recosplat import views as V


def run_one(model, lp, views: V.Views, n: int, device) -> tuple[dict, torch.Tensor, list[int]]:
    pool, held = V.split(len(views.rgb))
    ctx, held = V.pick(pool, n), V.held_out_sample(held)
    rec = A.reconstruct(model, V.to_tensor(views.rgb448[ctx] / 255.0, device))
    T_true = views.T_wc[ctx]
    s, T_tgt = V.map_targets(T_true, rec.T_wc, views.T_wc[held])
    row = {"model": "anysplat", "mode": "unposed_uncalibrated", "scene": views.name, "path": views.path,
           "texture": views.texture, "seed": views.seed, "n_views": n, **V.pose_scores(T_true, rec.T_wc)}
    K = views.K.copy()
    K[:2] *= A.IMAGE_SIZE
    row["focal_err"] = float(np.mean(rec.K[:, [0, 1], [0, 1]] / np.array([K[0, 0], K[1, 1]]) - 1))
    row |= V.depth_scores(views.depth[ctx], V.halve(rec.depth), 1 / s)
    Kn = torch.tensor(views.K, dtype=torch.float32, device=device).expand(1, len(held), 3, 3)
    near, far = (torch.full((1, len(held)), x, device=device) for x in (0.01, 100.0))

    def render(T):
        v = len(T)
        out = model.decoder.forward(rec.gaussians, T[None], Kn[:, :v], near[:, :v], far[:, :v],
                                    (A.IMAGE_SIZE, A.IMAGE_SIZE))
        return F.avg_pool2d(out.color[0].float().clamp(0, 1), 2)

    gt = V.to_tensor(views.rgb[held], device)
    row |= V.held_out_scores(render, T_tgt, gt, lp, refine=True)
    row |= {"gaussians": rec.n_gaussians, "pixels": rec.n_pixels, "seconds": rec.seconds, "peak_gb": rec.peak_mem_gb}
    with torch.no_grad():
        img = render(torch.tensor(T_tgt[:4], dtype=torch.float32, device=device))
    return row, img, held


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", type=Path, nargs="+", required=True)
    ap.add_argument("--pattern", nargs="+", default=["*_s*"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-views", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = sorted(f for d in a.scenes for p in a.pattern for f in d.glob(p + ".npz") if "_pp" not in f.stem)
    files = files[a.shard::a.num_shards][: a.limit or None]
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    model, _ = A.load_model(device)
    lp = M.Lpips(device)
    A.reconstruct(model, torch.rand(8, 3, A.IMAGE_SIZE, A.IMAGE_SIZE, device=device))  # warm-up
    rows = []
    for f in files:
        views = V.load_views(f)
        for n in a.n_views:
            if n > len(V.split(len(views.rgb))[0]):
                continue
            row, img, held = run_one(model, lp, views, n, device)
            row["gpu"] = torch.cuda.get_device_name(device)
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("scene", "n_views", "rot_err_deg", "known_psnr", "refined_psnr")}),
                  flush=True)
            if views.seed == 0:
                np.savez_compressed(a.out / f"img_{views.name}_n{n}_anysplat.npz", held=held[:4],
                                    pred=(img[:4].cpu().numpy() * 255).round().astype(np.uint8))
            torch.cuda.empty_cache()
        (a.out / f"rows_{a.shard}.json").write_text(json.dumps(rows, indent=1))
    print(f"shard {a.shard}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
