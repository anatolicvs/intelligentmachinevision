"""ReMemSplat on MuJoCo streams with exact cameras and exact depth, with its parts switched on and off.

    $REMEMSPLAT_ROOT/venv/bin/python -m perception.rememsplat.experiment --scenes DIR --out DIR --variants generator full

The scenes, the split into stream and held-out views, and the scores are those of perception/recosplat (views.py), so
one table can hold ReMemSplat, ReCoSplat and AnySplat. Held-out views have the true camera. The model gets the true
poses, the true K and, for the unit of length, the true depth. `--scale-factors` makes this unit wrong on purpose.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from integrations.anysplat import metrics as M
from perception.recosplat import views as V
from perception.rememsplat import upstream as U


def load(file: Path) -> tuple[V.Views, np.ndarray, np.ndarray]:
    """The views of a scene file, and the depth and K at the full 448 x 448 pixels."""
    views, d = V.load_views(file), np.load(file)
    return views, d["depth"], d["K"]


def run_one(model, lp, scene, n: int, variant: str, device, factor: float = 1.0, track: bool = False, laps: int = 1,
            unit_views: int | None = None):
    views, depth, K = scene
    pool, held = V.split(len(views.rgb))
    ctx, shown = V.pick(pool, n) * laps, V.held_out_sample(held)
    U.set_variant(model, variant)
    data = U.prepare(model, views.rgb448[ctx], K, views.T_wc[ctx], depth[ctx])
    r = U.run_stream(model, data, scale_factor=factor, unit_views=unit_views, keep_maps=track)
    Kn = torch.tensor(views.K, dtype=torch.float32)
    T = torch.tensor(views.T_wc[shown], dtype=torch.float32)
    gt = V.to_tensor(views.rgb[shown], device)
    img = U.render(model, r.maps[-1], T, Kn, 224)
    row = {"model": "rememsplat", "mode": "posed_calibrated", "variant": variant, "scene": views.name,
           "path": views.path, "texture": views.texture, "seed": views.seed, "n_views": n, "laps": laps, "scale_factor": factor,
           "unit_views": unit_views,
           **{f"known_{k}": v for k, v in V.image_scores(img, gt, lp).items()},
           "gaussians": r.map_sizes[-1], "seconds": r.seconds, "peak_gb": r.peak_gb, "unit_m": r.scale,
           "chunk_views": r.chunk_views, "chunk_tokens": r.chunk_tokens, "chunk_retrieved": r.chunk_retrieved,
           "gpu": torch.cuda.get_device_name(device)}
    if track:  # held-out views of the first chunk, scored again after every chunk
        last = ctx[r.chunk_views[0] - 1]
        early = V.held_out_sample([i for i in held if i <= last], 8)
        gt0 = V.to_tensor(views.rgb[early], device)
        T0 = torch.tensor(views.T_wc[early], dtype=torch.float32)
        row["map_sizes"] = r.map_sizes
        row["first_chunk_psnr"] = [V.image_scores(U.render(model, m, T0, Kn, 224), gt0, None)["psnr"] for m in r.maps]
    return row, img, shown


def key(row: dict) -> tuple:
    """What makes a row: scene, stream views, variant, unit factor, laps and the views that set the unit."""
    return row["scene"], row["n_views"], row["variant"], row["scale_factor"], row["laps"], row.get("unit_views")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", type=Path, nargs="+", required=True)
    ap.add_argument("--pattern", nargs="+", default=["*_s*"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-views", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--variants", nargs="+", default=["generator", "full"], choices=list(U.VARIANTS))
    ap.add_argument("--scale-factors", type=float, nargs="+", default=[1.0])
    ap.add_argument("--track", action="store_true", help="also score the map after each chunk")
    ap.add_argument("--unit-views", type=int, help="take the unit of length from this many first views (default: all)")
    ap.add_argument("--laps", type=int, default=1, help="stream the same views this many times")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = sorted(f for d in a.scenes for p in a.pattern for f in d.glob(p + ".npz") if "_pp" not in f.stem)
    files = files[a.shard::a.num_shards][: a.limit or None]
    a.out.mkdir(parents=True, exist_ok=True)
    table = a.out / f"rows_{a.shard}.json"
    rows = json.loads(table.read_text()) if table.exists() else []  # a restart only runs what is missing
    done = {key(r) for r in rows}
    device = torch.device("cuda")
    lp = M.Lpips(device)
    for refiner in sorted({U.VARIANTS[v][0] for v in a.variants}):
        model = None
        for f in files:
            scene = load(f)
            for n in a.n_views:
                if n > len(V.split(len(scene[0].rgb))[0]):
                    continue
                for variant in (v for v in a.variants if U.VARIANTS[v][0] == refiner):
                    for factor in a.scale_factors:
                        if (scene[0].name, n, variant, factor, a.laps, a.unit_views) in done:
                            continue
                        model = model or U.load_model(refiner, device)
                        row, img, shown = run_one(model, lp, scene, n, variant, device, factor, a.track, a.laps,
                                                  a.unit_views)
                        rows.append(row)
                        print(json.dumps({k: row[k] for k in ("scene", "n_views", "variant", "scale_factor",
                                                              "known_psnr", "gaussians", "seconds")}), flush=True)
                        if row["seed"] == 0 and factor == 1.0:
                            np.savez_compressed(a.out / f"img_{row['scene']}_n{n}_{variant}.npz", held=shown[:4],
                                                pred=(img[:4].cpu().numpy() * 255).round().astype(np.uint8),
                                                gt=(scene[0].rgb[shown[:4]] * 255).round().astype(np.uint8))
                        torch.cuda.empty_cache()
            part = table.with_suffix(".part")
            part.write_text(json.dumps(rows, indent=1))
            part.replace(table)
        del model
        torch.cuda.empty_cache()
    print(f"shard {a.shard}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
