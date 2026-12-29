"""Throughput of the per-scene gsplat fit: views per second against batch size and processes per GPU.

`run` fits one scene from true depth (gsplat_fit.fit, densification on) and writes views per second and the
peak GPU memory. With --nprocs P, P copies start together: each copy waits at a file barrier after its set-up,
so the timed windows overlap. `choose` reads all results and writes bench.json:
* batch B* = the smallest B with at least 90 % of the best single-process views per second;
* processes P* = the smallest P with at least 90 % of the best total views per second at B*, and with
  P x (peak memory of one process + 8 GB for the AnySplat model and LPIPS) under 80 % of the GPU memory.

Usage (AnySplat venv, one GPU):
    python -m integrations.anysplat.fit_bench run --scene F.npz --n 32 --batch 4 --views 2000 --out DIR
    python -m integrations.anysplat.fit_bench run ... --nprocs 4 --rank 0 --barrier DIR   (4 copies at once)
    python -m integrations.anysplat.fit_bench choose --dir DIR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def run(a) -> None:
    import torch

    from integrations.anysplat import gsplat_fit as GF
    from integrations.anysplat.experiment import context_indices, split_views, to_tensor

    dev = torch.device("cuda")
    d = np.load(a.scene)
    rgb, depth, T, K = d["rgb"], d["depth"], d["T_wc"], d["K"]
    pool, _ = split_views(len(rgb))
    ctx = context_indices(pool, a.n)
    imgs = to_tensor(rgb[ctx], dev)
    init = GF.init_from_depth(rgb[ctx].transpose(0, 3, 1, 2) / 255.0, depth[ctx], T[ctx], K)
    if a.barrier:  # wait until all copies have finished their set-up
        bdir = Path(a.barrier)
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / f"ready_{a.rank}").touch()
        while len(list(bdir.glob("ready_*"))) < a.nprocs:
            time.sleep(0.05)
    t0 = time.time()
    hist = GF.fit(init, imgs, T[ctx], K, lambda render_fn: {}, a.views, [0, a.views], densify=True, batch=a.batch)
    t1 = time.time()
    res = {"scene": Path(a.scene).stem, "n_context": a.n, "batch": a.batch, "nprocs": a.nprocs, "rank": a.rank,
           "views": a.views, "fit_seconds": hist[-1]["fit_seconds"], "views_per_s": a.views / hist[-1]["fit_seconds"],
           "t_start": t0, "t_end": t1, "peak_mem_gb": hist[-1]["peak_mem_gb"],
           "n_gaussians": hist[-1]["n_gaussians"], "gpu": torch.cuda.get_device_name(0),
           "gpu_mem_gb": torch.cuda.get_device_properties(0).total_memory / 1e9}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"bench_b{a.batch}_p{a.nprocs}_r{a.rank}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


def choose(a) -> None:
    rows = [json.loads(p.read_text()) for p in sorted(Path(a.dir).glob("bench_b*_p*_r*.json"))]
    single = {r["batch"]: r for r in rows if r["nprocs"] == 1}
    best_b = max(r["views_per_s"] for r in single.values())
    b_star = min(b for b, r in single.items() if r["views_per_s"] >= 0.9 * best_b)
    by_p = {}
    for r in rows:
        if r["batch"] == b_star:
            by_p.setdefault(r["nprocs"], []).append(r)
    total = {}
    for p, rs in by_p.items():
        span = max(r["t_end"] for r in rs) - min(r["t_start"] for r in rs)
        total[p] = {"views_per_s": sum(r["views"] for r in rs) / span, "peak_mem_gb_per_proc":
                    max(r["peak_mem_gb"] for r in rs), "copies": len(rs)}
    mem = rows[0]["gpu_mem_gb"]
    # each fit process of compare_fit also holds the AnySplat model and LPIPS: a.model_gb per process
    ok = {p: t for p, t in total.items() if p * (t["peak_mem_gb_per_proc"] + a.model_gb) <= 0.8 * mem}
    best_p = max(t["views_per_s"] for t in ok.values())
    p_star = min(p for p, t in ok.items() if t["views_per_s"] >= 0.9 * best_p)
    res = {"batch": b_star, "procs_per_gpu": p_star, "gpu_mem_gb": mem,
           "single_process": {str(b): {"views_per_s": r["views_per_s"], "peak_mem_gb": r["peak_mem_gb"]}
                              for b, r in sorted(single.items())},
           "processes_at_batch": {str(p): t for p, t in sorted(total.items())}}
    (Path(a.dir) / "bench.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--scene", required=True)
    r.add_argument("--n", type=int, default=32)
    r.add_argument("--batch", type=int, default=1)
    r.add_argument("--views", type=int, default=2000)
    r.add_argument("--out", required=True)
    r.add_argument("--nprocs", type=int, default=1)
    r.add_argument("--rank", type=int, default=0)
    r.add_argument("--barrier", default=None)
    c = sub.add_parser("choose")
    c.add_argument("--dir", required=True)
    c.add_argument("--model-gb", type=float, default=8.0, help="memory of the AnySplat model + LPIPS per process")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else choose(a)


if __name__ == "__main__":
    main()
