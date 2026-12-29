"""Throughput, GPU memory and cache size of a ReCoSplat stream against its length, for each cache policy.

The pictures come from one long MuJoCo scene (`integrations.anysplat.scenes --views 750`). Each run repeats `--reps`
times after a warm-up and the script keeps the median time of each chunk. Views per second of a chunk = its views
divided by its time, with the GPU synchronized at each chunk border. "average" = all views / total time, "end" = the
last chunk. The weights were trained with the policy "both"; the other policies serve for time and memory.

    python -m perception.recosplat.speed --scene FILE.npz --out FILE.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from perception.recosplat import kv_cache as C
from perception.recosplat import upstream as U
from perception.recosplat import views as V


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-views", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256, 400, 600])
    ap.add_argument("--policies", nargs="+", default=list(U.POLICIES), choices=U.POLICIES)
    ap.add_argument("--modes", nargs="+", default=["unposed_calibrated"], choices=U.MODES)
    ap.add_argument("--chunks", type=int, nargs="+", default=[8, 4])
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    device = torch.device("cuda")
    encoder = U.load_model(device)
    views = V.load_views(a.scene)
    pool, _ = V.split(len(views.rgb))
    pictures = V.to_tensor(views.rgb[pool], device)
    weights = torch.cuda.memory_allocated(device) - pictures.numel() * 4
    rows = []
    U.run_stream(encoder, pictures[:64], views.K, views.T_wc[pool[:64]])
    for mode in a.modes:
        U.set_mode(encoder, mode)
        for chunk in a.chunks:
            for policy in a.policies:
                if chunk != 8 and policy != "both":
                    continue
                U.set_policy(encoder, policy)
                for n in a.n_views:
                    if n > len(pool):
                        continue
                    # the first n views of the stream: the scene grows with n, as for a moving robot
                    runs = [U.run_stream(encoder, pictures[:n], views.K, views.T_wc[pool[:n]], chunk=chunk)
                            for _ in range(a.reps + 1)][1:]
                    sec = np.median([r.chunk_seconds for r in runs], 0)
                    v = np.array(runs[0].chunk_views)
                    s = C.Stream(n, chunk=chunk)
                    p = next(q for q in C.POLICIES if q.name == policy)
                    rows.append({
                        "gpu": torch.cuda.get_device_name(device), "mode": mode, "chunk": chunk, "policy": policy,
                        "n_views": n, "views_per_s_average": float(n / sec.sum()),
                        "views_per_s_end": float(v[-1] / sec[-1]), "chunk_ms_end": float(1000 * sec[-1]),
                        "chunk_seconds": sec.tolist(), "peak_gib": runs[0].peak_bytes / 2**30,
                        "weights_gib": weights / 2**30,
                        "cache_measured_bytes": runs[0].cache_used_bytes[-1],
                        "cache_allocated_bytes": runs[0].cache_allocated_bytes,
                        "cache_counted_bytes": C.cache_bytes(s, p),
                        "gaussians_kept": len(U.prune(runs[0].gaussians)["means"]), "reps": a.reps})
                    print(json.dumps({k: rows[-1][k] for k in ("mode", "chunk", "policy", "n_views",
                                      "views_per_s_average", "views_per_s_end", "peak_gib",
                                      "cache_measured_bytes")}), flush=True)
                    a.out.parent.mkdir(parents=True, exist_ok=True)
                    a.out.write_text(json.dumps(rows, indent=1))
                    del runs
                    torch.cuda.empty_cache()
    U.set_policy(encoder, "both")


if __name__ == "__main__":
    main()
