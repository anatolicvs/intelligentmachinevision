# SPDX-License-Identifier: Apache-2.0
"""Run the NumPy stereo VO (numpy_vo/) on many cuVSLAM sequence folders in parallel (own code).

    python -m integrations.stereo_vo.run_numpy_vo --seq $IMV_DATA/cuvslam/drone/*/ --modes ba pnp \
        --out $STEREO_VO_WS/runs/JOB/numpy_vo --workers 64

Modes: ba = sliding window on, pnp = motion from RANSAC and refinement only. One process per run, one BLAS thread.
Output: OUT/NAME_MODE.npy, the (N, 4, 4) camera-to-world poses (world = first camera), and OUT/runs.jsonl.
"""
from __future__ import annotations

import os

# One BLAS thread for each worker process: set before NumPy loads.
# ruff: noqa: E402
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import pathlib
import time

import numpy as np


def run_one(args: tuple[str, str, str, dict]) -> dict:
    folder, mode, out_dir, overrides = args
    from PIL import Image

    from integrations.stereo_vo.numpy_vo.pipeline import Config, StereoVO

    src = pathlib.Path(folder)
    meta = json.loads((src / "meta.json").read_text())
    cfg = Config(meta["fx"], meta["fy"], meta["cx"], meta["cy"], meta["baseline_m"], bundle_adjustment=mode == "ba",
                 **overrides)
    vo = StereoVO(cfg)
    n = len(list((src / "left").glob("*.png")))
    poses, failed, inliers, seconds = [], 0, [], 0.0
    try:
        for k in range(n):
            left = np.asarray(Image.open(src / "left" / f"{k:06d}.png").convert("L"))
            right = np.asarray(Image.open(src / "right" / f"{k:06d}.png").convert("L"))
            r = vo.process(left, right)
            poses.append(r.pose)
            failed += r.pnp_failed
            inliers.append(r.pnp_inliers)
            seconds += r.seconds
    except Exception as exc:  # one failed run must not stop the study; the record says why
        return {"sequence": src.name, "mode": mode, "method": f"numpy_vo_{mode}", "error": f"{type(exc).__name__}: {exc}"}
    out = pathlib.Path(out_dir) / f"{src.name}_{mode}.npy"
    tmp = out.with_suffix(f".{os.getpid()}.tmp.npy")   # two jobs on one run never write the same file
    np.save(tmp, np.stack(poses))
    tmp.replace(out)   # a preempted job never leaves half a file under the final name
    return {"sequence": src.name, "mode": mode, "method": f"numpy_vo_{mode}", "frames": n, "vo_s": round(seconds, 2),
            "ms_per_frame": round(1e3 * seconds / max(n, 1), 1), "pnp_failed": int(failed),
            "pnp_inliers_median": float(np.median(inliers[1:])) if n > 1 else 0.0, "trajectory": str(out),
            "overrides": overrides}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seq", nargs="+", type=pathlib.Path, required=True)
    ap.add_argument("--modes", nargs="+", choices=("ba", "pnp"), default=["ba", "pnp"])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Config overrides, e.g. features_max=500")
    ap.add_argument("--room-seeds", default="0,1",
                    help="room loops: only these seeds (default 0,1: the NumPy VO needs about 0.5 s per frame, "
                         "and a loop has 900 frames); 'all' for every seed. Drone flights: always all")
    args = ap.parse_args()
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = json.loads(value)
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = None if args.room_seeds == "all" else {int(x) for x in args.room_seeds.split(",")}

    def wanted(folder: pathlib.Path) -> bool:
        meta = json.loads((folder / "meta.json").read_text())
        room = "camera_hz" in meta                     # room loops of integrations/cuvslam/render.py
        return not room or seeds is None or meta.get("seed") in seeds

    jobs = [(str(f), m, str(args.out), overrides) for f in args.seq for m in args.modes
            if (f / "meta.json").exists() and wanted(f)]
    # Resume after a preemption: skip runs whose record is in runs.jsonl and whose poses file exists.
    done = set()
    if (args.out / "runs.jsonl").exists():
        for line in (args.out / "runs.jsonl").read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r and pathlib.Path(r.get("trajectory", "")).exists():
                done.add((r["sequence"], r["mode"]))
    jobs = [j for j in jobs if (pathlib.Path(j[0]).name, j[1]) not in done]
    # Long sequences first, so the pool does not wait for one long run at the end.
    jobs.sort(key=lambda j: -json.loads((pathlib.Path(j[0]) / "meta.json").read_text()).get("frames", 0))
    workers = max(1, min(args.workers, len(jobs)))
    start = time.time()
    with mp.get_context("spawn").Pool(workers) as pool, (args.out / "runs.jsonl").open("a") as fh:
        for rec in pool.imap_unordered(run_one, jobs):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    print(json.dumps({"runs": len(jobs), "workers": workers, "seconds": round(time.time() - start, 1)}))


if __name__ == "__main__":
    main()
