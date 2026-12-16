"""Latency of GR00T-N1-2B for each number of denoising steps K, and throughput for larger batches.

Parts that are timed (CUDA synchronized, one GPU, nothing else on it):
    transforms   policy.apply_transforms (CPU: crop, resize, tokenization, normalization)
    backbone     Eagle-2 vision tower + 12 LLM layers (gr00t/model/backbone/eagle_backbone.py:180-200)
    head_K       action head with K Euler steps (flow_matching_action_head.py:322-376)
    policy_K     the whole Gr00tPolicy.get_action call (policy.py:146-180)

    python -m vla.gr00t_n1.latency --out results/latency.json
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch

from vla.gr00t_n1 import common, pins


def timed(fn, repeats: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - t)
    return out


def summary(xs: list[float]) -> dict:
    ms = np.asarray(xs) * 1e3
    return {"median_ms": float(np.median(ms)), "p10_ms": float(np.quantile(ms, 0.1)),
            "p90_ms": float(np.quantile(ms, 0.9)), "min_ms": float(ms.min()), "max_ms": float(ms.max()),
            "n": len(xs)}


def run(out: str, steps: list[int], repeats: int, warmup: int, batches: list[int]) -> dict:
    from gr00t.model.policy import unsqueeze_dict_values

    common.seed_all(pins.NOISE_SEED)
    policy = common.load_policy()
    dataset = common.load_dataset(pins.demo_dir(), policy)
    obs = dataset.get_step_data(0, 0)
    model = policy.model
    res = {"source": "latency.run", "env": common.env_info(), "repeats": repeats, "warmup": warmup,
           "batch_1": {}, "batched": []}

    res["batch_1"]["transforms"] = summary(timed(lambda: policy.apply_transforms(unsqueeze_dict_values(dict(obs))),
                                                 repeats, warmup))
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        normalized = policy.apply_transforms(unsqueeze_dict_values(dict(obs)))
        bb_in, ah_in = model.prepare_input(normalized)
        res["batch_1"]["backbone"] = summary(timed(lambda: model.backbone(bb_in), repeats, warmup))
        bb = model.backbone(bb_in)
        for k in steps:
            model.action_head.num_inference_timesteps = k
            res["batch_1"][f"head_{k}"] = summary(timed(lambda: model.action_head.get_action(bb, ah_in),
                                                        repeats, warmup))
    for k in steps:
        policy.denoising_steps = k
        res["batch_1"][f"policy_{k}"] = summary(timed(lambda: policy.get_action(dict(obs)), repeats, warmup))
        print(f"[latency] K={k}: policy {res['batch_1'][f'policy_{k}']['median_ms']:.1f} ms", flush=True)

    # Throughput of the model call (transforms excluded) for larger batches, K = 4.
    policy.denoising_steps = pins.DENOISING_STEPS_DEFAULT
    for b in batches:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            normalized = policy.apply_transforms(common.batch_obs(obs, b))
            t = timed(lambda: model.get_action(normalized), max(5, repeats // 10), 2)
        row = {"batch": b, **summary(t),
               "chunks_per_s": float(b / np.median(t)),
               "peak_memory_gib": float(torch.cuda.max_memory_allocated() / 2**30),
               "gpu_memory_gib": float(torch.cuda.get_device_properties(0).total_memory / 2**30)}
        res["batched"].append(row)
        print(f"[latency] batch {b}: {row['chunks_per_s']:.0f} chunks/s, peak {row['peak_memory_gib']:.1f} GiB",
              flush=True)
    common.write_json(out, res)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 128, 512, 1024])
    a = ap.parse_args()
    run(a.out, a.steps, a.repeats, a.warmup, a.batches)
    return 0


if __name__ == "__main__":
    sys.exit(main())
