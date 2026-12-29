"""Seconds per scene: AnySplat feed-forward against per-scene gsplat, on the MuJoCo scenes of scenes.py.

For each scene and N context views (same split as experiment.py), it measures the held-out PSNR, SSIM and
LPIPS against wall time for three methods:
* AnySplat, one forward pass (gt-pose protocol of experiment.py, true K);
* AnySplat + post-optimisation from its Gaussians (gsplat_fit start `anysplat`);
* per-scene 3DGS from true depth (gsplat_fit start `depth`, with densification).

Usage (AnySplat venv, one process per GPU):
    python -m integrations.anysplat.compare_fit --scenes DIR --out DIR --shard 0 --num-shards 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from integrations.anysplat import geometry as G
from integrations.anysplat import gsplat_fit as GF
from integrations.anysplat import metrics as M
from integrations.anysplat import upstream as U
from integrations.anysplat.experiment import context_indices, nvs_scores, split_views, to_tensor

STEPS_DEPTH = 7000
CKPT_DEPTH = [0, 250, 500, 1000, 2000, 4000, 7000]
STEPS_ANY = 2000
CKPT_ANY = [0, 100, 250, 500, 1000, 2000]
# arXiv 2505.23716v2, source L403; "colour" for all SH coefficients
PAPER_POST_OPT_LR = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--n-views", type=int, nargs="+", default=[8, 32])
    ap.add_argument("--pattern", nargs="+", default=["*_tex_s*.npz", "*_coarse_s*.npz"])
    ap.add_argument("--steps-depth", type=int, default=STEPS_DEPTH)
    ap.add_argument("--steps-any", type=int, default=STEPS_ANY)
    ap.add_argument("--batch-views", type=int, default=1, help="views per optimisation step (1..8)")
    ap.add_argument("--procs-per-gpu", type=int, default=1, help="recorded only: fits that share this GPU")
    a = ap.parse_args()
    dev = torch.device("cuda")
    files = sorted({f for p in a.pattern for f in Path(a.scenes).glob(p) if "_pp" not in f.stem})
    files = files[a.shard::a.num_shards]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, _ = U.load_model(dev)
    lp = M.Lpips(dev)
    rows = []
    for f in files:
        d = np.load(f)
        rgb, depth, T_true, K = d["rgb"], d["depth"], d["T_wc"], d["K"]
        h, w = rgb.shape[1:3]
        pool, test = split_views(len(rgb))
        imgs = to_tensor(rgb, dev)
        gt = imgs[test]
        for n in a.n_views:
            ctx = context_indices(pool, n)
            rec = U.reconstruct(model, imgs[ctx])
            s, R, t = G.umeyama_sim3(T_true[ctx][:, :3, 3], rec.T_wc[:, :3, 3]) if n >= 3 else \
                G.align_sim3_poses(T_true[ctx], rec.T_wc)
            T_ctx_any = np.stack([G.apply_sim3_to_pose(s, R, t, T) for T in T_true[ctx]])
            T_tgt_any = np.stack([G.apply_sim3_to_pose(s, R, t, T) for T in T_true[test]])
            Kt = np.repeat(K[None], len(test), 0)

            def ev_any(render_fn):
                return {k: float(np.mean(v)) for k, v in nvs_scores(render_fn(T_tgt_any, Kt), gt, lp).items()}

            def ev_true(render_fn):
                return {k: float(np.mean(v)) for k, v in nvs_scores(render_fn(T_true[test], Kt), gt, lp).items()}

            base = {"scene": f.stem, "path": str(d["path"]), "seed": int(d["seed"]), "n_views": n,
                    "texture": str(d["texture"]) if "texture" in d.files else "fine",
                    "anysplat_seconds": rec.seconds, "batch_views": a.batch_views,
                    "procs_per_gpu": a.procs_per_gpu}
            init_b = GF.init_from_anysplat(rec.gaussians)
            hist_b = GF.fit(init_b, imgs[ctx], T_ctx_any, K, ev_any, a.steps_any, CKPT_ANY, densify=False,
                            lrs=PAPER_POST_OPT_LR, batch=a.batch_views)
            init_a = GF.init_from_depth(rgb[ctx].transpose(0, 3, 1, 2) / 255.0, depth[ctx], T_true[ctx], K)
            hist_a = GF.fit(init_a, imgs[ctx], T_true[ctx], K, ev_true, a.steps_depth, CKPT_DEPTH, densify=True,
                            batch=a.batch_views)
            rows.append({**base, "anysplat_post": hist_b, "gsplat_depth": hist_a})
            print(json.dumps({"scene": f.stem, "n": n, "any0": hist_b[0]["psnr"], "any_end": hist_b[-1]["psnr"],
                              "gs_end": hist_a[-1]["psnr"], "gs_sec": hist_a[-1]["fit_seconds"]}), flush=True)
            (out / f"fit_rows_{a.shard}.json").write_text(json.dumps(rows, indent=1))
            del rec
            torch.cuda.empty_cache()
    print(f"shard {a.shard}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
