"""TartanAir with the protocol and the metric code of the authors, for several variants of the model.

    python -m perception.rememsplat.benchmark --data DIR --depth-model DIR --cache DIR --out DIR \\
        --list third_party/ReMemSplat/scripts/tartanair_v2_20envs.txt --frames 768 --variants generator full

Every third frame is held out. The other frames enter in chunks of 24 at 252 x 252 pixels, with the true cameras. The
unit of length comes from the metric depth model. The script calls evaluate_streaming_sequence of the pinned
scripts/eval_sequence.py, so pictures, scores and number of Gaussians are those of the paper's protocol. Frames: V2
takes an even sample of the trajectory, V1 the first ones (0: all). A trajectory with fewer frames is left out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from perception.rememsplat import upstream as U
from perception.rememsplat.fetch import read_list


def finished(out: Path) -> dict[tuple, dict]:
    """(trajectory, frames, variant) -> row of every run that any earlier job wrote into this folder."""
    rows = [r for f in sorted(out.glob("rows_*.json")) for r in json.loads(f.read_text())]
    return {(r["sequence"], r["frames"], r["variant"]): r for r in rows if not r.get("out_of_memory")}


def write(path: Path, rows: list[dict]) -> None:
    """Replace the file in one step, because other processes read it at the same time."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(rows, indent=1))
    part.replace(path)


def protocol(E, a, name: str, frames: int):
    """The options of the upstream evaluation, as scripts/run_benchmark.py sets them."""
    sys.argv = ["eval_sequence", "--dataset", "tartanair" if a.version == 1 else "tartanair_v2", "--data-root",
                str(a.data), "--sequence", name, "--total-frames", str(frames), "--depth-model", str(a.depth_model),
                "--depth-cache", str(a.cache), "--novelty-render-views", "4", "--output", str(a.out)]
    if not a.renders:
        sys.argv.append("--no-save-renders")
    return E.parse_args()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--version", type=int, default=2, choices=[1, 2])
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=[768])
    ap.add_argument("--variants", nargs="+", default=["generator", "full"], choices=list(U.VARIANTS))
    ap.add_argument("--depth-model", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--renders", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    jobs = [(name, n, f or n) for f in a.frames for name, n in read_list(a.list) if (f or n) <= n]
    jobs = sorted(jobs, key=lambda j: -j[2])[a.shard::a.num_shards][: a.limit or None]
    a.out.mkdir(parents=True, exist_ok=True)
    table = a.out / f"rows_{os.environ.get('SLURM_JOB_ID', 'local')}_{a.shard}.json"
    device = torch.device("cuda")
    rows = []
    for refiner in sorted({U.VARIANTS[v][0] for v in a.variants}):
        variants, model = [v for v in a.variants if U.VARIANTS[v][0] == refiner], None
        for name, total, frames in jobs:
            done = finished(a.out)  # a second job, or a restart, only does what is missing
            todo = [v for v in variants if (name, frames, v) not in done]
            if not todo:
                continue
            model = model or U.load_model(refiner, device)
            E = model.evaluator
            args = protocol(E, a, name, frames)
            (seq,) = E.discover_sequences(args)
            if len(seq.image_paths) != frames:
                raise ValueError(f"{name}: {len(seq.image_paths)} of {frames} frames on the disk")
            data = E.attach_metric_depths(E.load_sequence(seq, args.resize), seq, args, device)
            for variant in todo:
                U.set_variant(model, variant)
                out = a.out / f"{name.replace('/', '__')}_{frames}_{variant}"
                out.mkdir(parents=True, exist_ok=True)
                E.seed_all(0)
                t0 = time.perf_counter()
                try:
                    last = E.evaluate_streaming_sequence(model, seq, data, args, device, out)
                except torch.OutOfMemoryError as err:
                    print(f"out of memory: {name} {frames} {variant}: {err}", flush=True)
                    rows.append({"sequence": name, "version": a.version, "frames": frames, "variant": variant,
                                 "full_length": frames == total, "out_of_memory": True})
                    write(table, rows)
                    torch.cuda.empty_cache()
                    continue
                views = last[-1]["cumulative_input_views"]
                rows.append({"sequence": name, "version": a.version, "frames": frames, "total_frames": total,
                             "full_length": frames == total, "variant": variant, "n_views": views,
                             "psnr": last[-1]["holdout_psnr"], "ssim": last[-1]["holdout_ssim"],
                             "lpips": last[-1]["holdout_lpips"], "gaussians": last[-1]["cumulative_gaussians"],
                             "map_sizes": [r["cumulative_gaussians"] for r in last],
                             "seconds": last[0]["inference_sec"], "wall_seconds": time.perf_counter() - t0,
                             "peak_gib": last[0]["peak_inference_allocated_gib"],
                             "gpu": torch.cuda.get_device_name(device)})
                print(json.dumps({k: rows[-1][k] for k in ("sequence", "variant", "n_views", "psnr", "ssim", "lpips",
                                                           "gaussians", "seconds")}), flush=True)
                write(table, rows)
                torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()
    print(f"shard {a.shard}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
