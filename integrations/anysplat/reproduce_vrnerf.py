"""Reproduce the VR-NeRF rows of AnySplat Table 1 (arXiv 2505.23716v2, source L433-436) on an open subset.

Data: fetch_eyeful.py (4 scenes of the paper, 3 view selections each, MIT license). Settings, as the paper
describes them (appendix "Evaluation Setting", L771) and with the upstream evaluation code (src/eval_nvs.py):
* dense 64: the 72 selected images sorted by name; every 9th is a test view (8 tests, 64 inputs);
* dense 32: every second of the 72 (36 images); every 9th is a test view (4 tests, 32 inputs);
* sparse 16 and sparse 3: the 32 and 6 images nearest to the anchor, sorted by name; every second is a
  test view (16 + 16 and 3 + 3).
The target poses come from the upstream test-time alignment (src/eval_nvs.py:69-88): the aggregator sees the
context and target images; the translations get the ratio of the mean context translations.
Images: upstream preprocessing (shorter side to 448, centre crop). Metrics: PSNR, SSIM, LPIPS (VGG).

Usage (AnySplat venv): python -m integrations.anysplat.reproduce_vrnerf --data DIR --out DIR --shard 0 --num-shards 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from integrations.anysplat import metrics as M
from integrations.anysplat import upstream as U
from integrations.anysplat.experiment import nvs_scores

PAPER = {  # Table 1, VR-NeRF rows of "Ours" (source L436): PSNR, SSIM, LPIPS
    "sparse3": (20.63, 0.738, 0.339), "sparse16": (22.32, 0.784, 0.304),
    "dense32": (23.09, 0.781, 0.230), "dense64": (22.13, 0.779, 0.250),
}


def settings(sel_nearest_first: list[str]) -> dict[str, tuple[list[str], list[str]]]:
    """name -> (context names, test names)."""
    out = {}
    allv = sorted(sel_nearest_first)
    for key, imgs, every in (("dense64", allv, 9), ("dense32", allv[::2], 9),
                             ("sparse16", sorted(sel_nearest_first[:32]), 2),
                             ("sparse3", sorted(sel_nearest_first[:6]), 2)):
        test = [n for i, n in enumerate(imgs) if i % every == 0]
        ctx = [n for i, n in enumerate(imgs) if i % every != 0]
        out[key] = (ctx, test)
    return out


def load(folder: Path, names: list[str], dev) -> torch.Tensor:
    return torch.stack([U.preprocess(np.asarray(Image.open(folder / f"{n}.jpg").convert("RGB")))[0]
                        for n in names]).to(dev)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    dev = torch.device("cuda")
    data = Path(a.data)
    sel = json.loads((data / "selection.json").read_text())
    jobs = [(s, k) for s in sorted(sel) for k in sorted(sel[s])][a.shard::a.num_shards]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, _ = U.load_model(dev)
    lp = M.Lpips(dev)
    rows = []
    for scene, seed in jobs:
        for key, (ctx, test) in settings(sel[scene][seed]).items():
            ci = load(data / scene / "images_8", ctx, dev)
            ti = load(data / scene / "images_8", test, dev)
            rec = U.reconstruct(model, ci)
            T_up, K_up, scale = U.predict_extra_poses(model, ci, ti, rec.T_wc)
            col, _, _ = U.render(model, rec.gaussians, T_up, K_up, U.IMAGE_SIZE, U.IMAGE_SIZE)
            sc = nvs_scores(col, ti, lp)
            row = {"scene": scene, "seed": int(seed), "setting": key, "n_ctx": len(ctx), "n_test": len(test),
                   "seconds": rec.seconds, "n_gaussians": rec.n_gaussians, "peak_mem_gb": rec.peak_mem_gb,
                   "scale_factor": scale, **{k: float(np.mean(v)) for k, v in sc.items()}}
            rows.append(row)
            print(json.dumps(row), flush=True)
            (out / f"vrnerf_rows_{a.shard}.json").write_text(json.dumps(rows, indent=1))
            if seed == "0":
                np.savez_compressed(out / f"vrnerf_{scene}_{key}.npz",
                                    gt=(ti[:4].cpu().numpy() * 255).astype(np.uint8),
                                    pred=(col[:4].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
            del rec
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
