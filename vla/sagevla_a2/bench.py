"""Latency of one chunk on one GPU alone, and the action difference of float16 against bfloat16 (ours).

    python -m vla.sagevla_a2.bench --checkpoint CKPT --stats-path STATS --episode EP.npz --dtype bfloat16 --out A.json
    python -m vla.sagevla_a2.bench --checkpoint CKPT --stats-path STATS --episode EP.npz --dtype float16 --out B.json
    python -m vla.sagevla_a2.bench --compare A.json B.json

The closed-loop evaluation shares each GPU among several servers, so its chunk times include waiting.
This tool runs one policy alone on one GPU. It replays a recorded held-out episode open loop: it plans a chunk
every 25 steps, as in the closed loop, for each reasoning mode. The noise of each chunk comes from the same seed,
so two runs with different float types get the same inputs and the same noise. `--compare` gives the difference of
their joint targets (radians). The float16 run stands in for a T4, which has no bfloat16 tensor cores.
One process holds one float type: `policy.use_fp16_autocast` changes a module function of upstream.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import resource
import sys
import time

import numpy as np

from . import pins

WARMUP_CHUNKS = 2   # the first chunks of a process include the Triton autotuning of the linear-attention kernels


def run(args) -> dict:
    import torch

    from vla.nemotron_vla import data
    from vla.nemotron_vla import pins as nv

    from .policy import SageVLAPolicy

    arrays, meta = data.load(args.episode)
    instruction = args.instruction or nv.SO101_INSTRUCTIONS[meta["goal"]]
    out = {"checkpoint": str(args.checkpoint), "episode": args.episode.name, "instruction": instruction,
           "dtype": args.dtype, "steps": args.steps, "modes": {}}
    policy = None
    for mode in args.modes:
        t0 = time.time()
        if policy is None:
            policy = SageVLAPolicy(args.checkpoint, device=args.device, reasoning=mode, dtype=args.dtype,
                                   stats_path=args.stats_path)
            out["load_seconds"] = round(time.time() - t0, 1)
            out["info"] = policy.info()
        policy.reasoning = mode
        policy.timing.per_chunk.clear()
        policy.reset(instruction, args.seed)
        chunks = []
        for t in range(min(args.steps, len(arrays["obs"]))):
            images = {cam: arrays[f"images_{cam}"][t] for cam in pins.CAMERAS}
            policy._frames.append(policy._clip_frame(images[next(iter(pins.CAMERAS))]))
            if t % pins.EXECUTE_STEPS == 0:
                chunks.append(policy.predict_chunk(images, arrays["obs"][t], t))
        ms = 1000 * np.asarray(policy.timing.per_chunk[WARMUP_CHUNKS:] or policy.timing.per_chunk)
        out["modes"][mode] = {"chunks": len(chunks), "first_chunk_ms": round(1000 * policy.timing.per_chunk[0], 1),
                              "median_ms": round(float(np.median(ms)), 1), "mean_ms": round(float(ms.mean()), 1),
                              "p90_ms": round(float(np.percentile(ms, 90)), 1), "finite": bool(np.isfinite(chunks).all()),
                              "texts": policy.texts[:3]}
        np.save(args.out.with_suffix(f".{mode}.npy"), np.stack(chunks))
        print(f"[bench] {args.dtype} {mode}: {out['modes'][mode]['median_ms']} ms median, "
              f"{out['modes'][mode]['first_chunk_ms']} ms first chunk", flush=True)
    out["gpu_max_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if args.device == "cuda" else 0.0
    out["host_peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    return out


def compare(a: pathlib.Path, b: pathlib.Path) -> dict:
    ja, jb = json.loads(a.read_text()), json.loads(b.read_text())
    out = {"a": ja["dtype"], "b": jb["dtype"], "modes": {}}
    for mode in ja["modes"]:
        if mode not in jb["modes"]:
            continue
        xa, xb = np.load(a.with_suffix(f".{mode}.npy")), np.load(b.with_suffix(f".{mode}.npy"))
        d = np.abs(xa - xb)
        out["modes"][mode] = {"chunks": int(len(xa)), "max_abs_rad": round(float(d.max()), 5),
                              "mean_abs_rad": round(float(d.mean()), 5),
                              "first_chunk_max_abs_rad": round(float(d[0].max()), 5),
                              "latency_ratio_b_over_a": round(jb["modes"][mode]["median_ms"] / ja["modes"][mode]["median_ms"], 2)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=pathlib.Path)
    parser.add_argument("--stats-path", type=pathlib.Path)
    parser.add_argument("--episode", type=pathlib.Path, help="a recorded episode (collect.py, episodes/ep_*.npz)")
    parser.add_argument("--instruction", default=None)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--modes", nargs="+", default=list(pins.REASONING_MODES))
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--compare", nargs=2, type=pathlib.Path)
    args = parser.parse_args()
    if args.compare:
        result = compare(*args.compare)
        print(json.dumps(result, indent=1))
        if args.out:
            args.out.write_text(json.dumps(result, indent=1) + "\n")
        return 0
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
