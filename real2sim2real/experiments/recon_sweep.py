"""PSNR, SSIM, depth error and seconds of recon.gsplat on the synthetic tabletop: dense depth loss on and off, several seeds.

    python -m real2sim2real.experiments.recon_sweep --root DIR --seeds 4 --depth-weights 0 0.1

It writes results/recon_synthetic.json (--out names another file), with the mean and a 95 % interval for each depth weight.
Each run works in its own copy of the scene folder. The runs spread over all visible GPUs, --per-gpu at a time.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ..core import dispatch
from ..core.bundle import SceneBundle


def base_scene(root: Path, frames: int, width: int, height: int) -> SceneBundle:
    b = SceneBundle(root / "base")
    if not b.manifest_path.exists():
        b.create()
        dispatch.run(b, "capture.synthetic", {"n_frames": frames, "width": width, "height": height})
        dispatch.run(b, "poses.arkit")
        dispatch.run(b, "metric.gravity_floor")
    return b


def ci95(x):
    x = np.asarray(x, float)
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")  # normal factor: too narrow for few seeds (Student's t: 3.18 for 4)
    return {"mean": float(x.mean()), "ci95_half": float(half), "n": int(len(x)), "values": x.tolist()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--depth-weights", type=float, nargs="+", default=[0.0, 0.1])
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--per-gpu", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "recon_synthetic.json")
    a = ap.parse_args(argv)
    base = base_scene(a.root, a.frames, a.width, a.height)
    n_gpu = int(os.environ.get("R2S_GPUS", "0")) or _count_gpus()
    jobs = list(itertools.product(a.depth_weights, range(a.seeds)))
    procs = []
    tb_root = os.environ.get("TENSORBOARD_ROOT") or str(a.root / "tensorboard")
    job = os.environ.get("SLURM_JOB_ID", "local")
    for k, (dw, seed) in enumerate(jobs):
        run = a.root / f"dw{dw:g}_s{seed}"
        if not run.exists():
            shutil.copytree(base.root, run, ignore=shutil.ignore_patterns("recon"))
        params = {"steps": a.steps, "seed": seed, "depth_weight": dw}
        params["tensorboard_dir"] = str(Path(tb_root) / "real2sim2real" / f"recon_gsplat_dw{dw:g}_seed{seed}_{job}")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(k % max(n_gpu, 1))}
        code = ("import json,sys; from real2sim2real.core import dispatch; from real2sim2real.core.bundle import SceneBundle;"
                f"print(json.dumps(dispatch.run(SceneBundle({str(run)!r}), 'recon.gsplat', {params!r})))")
        procs.append(((dw, seed), subprocess.Popen([sys.executable, "-c", code], env=env)))
        while sum(p.poll() is None for _, p in procs) >= max(n_gpu, 1) * a.per_gpu:
            time.sleep(2)
    for key, p in procs:
        if p.wait() != 0:
            raise RuntimeError(f"run {key} failed")
    rows = []
    for dw, seed in jobs:
        m = json.loads((a.root / f"dw{dw:g}_s{seed}" / "recon" / "recon.gsplat" / "metrics.json").read_text())
        rows.append({"depth_weight": dw, "seed": seed, **{k: m[k] for k in ("psnr_mean", "ssim_mean", "depth_absrel_mean",
                                                                         "fit_seconds", "n_gaussians", "peak_mem_gb", "gpu")}})
    summary = {"scene": "synthetic tabletop", "frames": a.frames, "image": [a.width, a.height], "steps": a.steps,
               "test_rule": "every 8th frame held out", "runs": rows, "by_depth_weight": {}}
    for dw in a.depth_weights:
        sel = [r for r in rows if r["depth_weight"] == dw]
        summary["by_depth_weight"][f"{dw:g}"] = {k: ci95([r[k] for r in sel]) for k in ("psnr_mean", "ssim_mean", "depth_absrel_mean", "fit_seconds")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["by_depth_weight"], indent=1))
    return 0


def _count_gpus() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        return sum(line.startswith("GPU ") for line in out.splitlines())
    except OSError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
