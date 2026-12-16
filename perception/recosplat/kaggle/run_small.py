"""The measurements of the Kaggle notebook: one small scene, three input modes, the cache and a pose-error probe.

    python -m perception.recosplat.kaggle.run_small --scene scene.npz --out DIR

Writes DIR/results.json and DIR/held_out.png. The notebook calls `measure` directly. It calls the lesson modules and
holds no model code.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from perception.recosplat import experiment as E
from perception.recosplat import kv_cache as C
from perception.recosplat import pose_gap as P
from perception.recosplat import probe as B
from perception.recosplat import upstream as U
from perception.recosplat import views as V


def cache_rows(encoder, views: V.Views, n_views, device) -> list[dict]:
    pool, _ = V.split(len(views.rgb))
    pictures, rows = V.to_tensor(views.rgb[pool], device), []
    U.set_mode(encoder, "unposed_calibrated")
    for policy in ("no compression", "both"):
        U.set_policy(encoder, policy)
        for n in n_views:
            r = U.run_stream(encoder, pictures[:n], views.K)
            p = next(q for q in C.POLICIES if q.name == policy)
            rows.append({"policy": policy, "n_views": n, "views_per_s": n / r.seconds, "peak_gb": r.peak_bytes / 1e9,
                         "cache_mb": r.cache_used_bytes[-1] / 1e6, "counted_mb": C.cache_bytes(C.Stream(n), p) / 1e6})
            torch.cuda.empty_cache()
    U.set_policy(encoder, "both")
    return rows


def probe_rows(encoder, views: V.Views, n: int, turns, device) -> list[dict]:
    """How the new points answer a known turn of the last chunk: do they move back, do they become transparent?"""
    pool, _ = V.split(len(views.rgb))
    ctx = V.pick(pool, n)
    pictures = V.to_tensor(views.rgb[ctx], device)
    T = np.linalg.inv(views.T_wc[ctx[0]]) @ views.T_wc[ctx]
    U.set_mode(encoder, "posed_calibrated")
    rows = []
    for arm in ("compare", "blind"):
        for deg in (0.0, *turns):
            turn = P.perturb(np.eye(4), [0.3, 1.0, 0.0], deg, [0, 0, 0])
            T_used, log = T.copy(), []
            T_used[-8:] = T[-8:] @ turn
            with B.blind(encoder, arm == "blind"), B.local_points(encoder, log):
                U.run_stream(encoder, pictures, views.K, T_used)
            x, opacity = log[-1]
            if deg == 0:
                x0, w0 = x, opacity * (opacity > U.OPACITY_MIN)
            rows.append({"arm": arm, "turn_deg": deg, "corrected_share": B.corrected_share(x0, x, turn, w0) if deg else 0.0,
                         "kept_share": float((opacity > U.OPACITY_MIN).float().mean())})
    return rows


def measure(scene: Path, out: Path, n_views=(8, 16, 32, 64), probe_views: int = 32) -> dict:
    """All rows of the notebook, also written to out/results.json. Each mode row keeps the PSNR of each held-out view."""
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t0 = time.time()
    encoder = U.load_model(device)
    views = V.load_views(Path(scene))
    res = {"gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
           "torch": torch.__version__, "load_seconds": time.time() - t0, "modes": []}
    print(f"model on {res['gpu']} after {res['load_seconds']:.0f} s", flush=True)
    for n in n_views:
        for mode in U.MODES:
            row, img, held = E.run_one(encoder, None, views, n, mode, device)
            row["held"] = held
            res["modes"].append(row)
            print(f"{n:>3} pictures, {mode:<21} rotation error {row['rot_err_deg']:.2f} deg, held-out PSNR "
                  f"{row['known_psnr']:.2f} dB at the true pose, {n / row['seconds']:.1f} pictures/s", flush=True)
            if n == max(n_views):
                res.setdefault("pictures", {})[mode] = img[:4].float().cpu().numpy().transpose(0, 2, 3, 1)
            torch.cuda.empty_cache()
    res["cache"] = cache_rows(encoder, views, n_views, device)
    res["probe"] = probe_rows(encoder, views, probe_views, (1.0, 2.0, 4.0), device)
    res["seconds"] = time.time() - t0
    pictures = res.pop("pictures")
    (out / "results.json").write_text(json.dumps(res, indent=1))
    res["pictures"] = pictures
    print(f"done after {res['seconds']:.0f} s", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-views", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--probe-views", type=int, default=32)
    ap.add_argument("--memory-gb", type=float, default=0, help="stop above this GPU memory (a test for a smaller GPU)")
    a = ap.parse_args()
    if a.memory_gb:
        torch.cuda.set_per_process_memory_fraction(a.memory_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory)
    res = measure(a.scene, a.out, a.n_views, a.probe_views)
    from PIL import Image

    views = V.load_views(a.scene)
    held = res["modes"][-1]["held"]
    rows = [views.rgb[held[:4]], *res["pictures"].values()]
    sheet = np.concatenate([np.concatenate(list(r), 1) for r in rows], 0)
    Image.fromarray((sheet.clip(0, 1) * 255).round().astype(np.uint8)).save(a.out / "held_out.png")


if __name__ == "__main__":
    main()
