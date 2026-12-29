"""RADIO in FP32 (the deploy protocol) against TF32 and BF16 (faster rollouts): speed and difference (ours).

    python -m vla.rl_post_training.precision --out $R/precision.json [--frames 64]

The frames are SO-101 demonstration frames of the Nemotron-VLA pipeline (both cameras, the stored instruction
index and state). Reference: FP32 with one image for each call, as serve.py computes it. For each variant the
tool reports the time for one image at batch 64, the relative feature error and the change of the action that
the chain policy samples from the same noise. The spread of the action over 8 noise draws is the scale.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import sys
import time

import numpy as np
import torch

from vla.nemotron_vla import encoders

from . import pins
from .chain import ChainPolicy
from .inference import unit_images


@contextlib.contextmanager
def precision(name: str):
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = name == "tf32"
    try:
        if name == "bf16":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                yield
        else:
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def frames(n: int) -> dict:
    eps = sorted((pins.NVLA_RUN / "data" / "so101" / "episodes").glob("ep_*.npz"))
    out = {"side": [], "wrist_cam": [], "obs": [], "text": []}
    per = max(1, n // len(eps[:8]))
    for f in eps[:8]:
        with np.load(f) as z:
            idx = np.linspace(0, len(z["obs"]) - 1, per).astype(int)
            out["side"].append(z["images_side"][idx])
            out["wrist_cam"].append(z["images_wrist_cam"][idx])
            out["obs"].append(z["obs"][idx])
            out["text"].append(z["instruction_id"][idx])
    return {k: np.concatenate(v)[:n] for k, v in out.items()}


@torch.no_grad()
def features(radio, imgs: np.ndarray, name: str, batch: int) -> tuple[np.ndarray, float]:
    out = []
    torch.cuda.synchronize()
    t = time.perf_counter()
    for s in range(0, len(imgs), batch):
        with precision(name):
            summary, _ = radio(unit_images(imgs[s:s + batch], "cuda"))
        out.append(summary.float().cpu().numpy())
    torch.cuda.synchronize()
    return np.concatenate(out), (time.perf_counter() - t) / len(imgs) * 1e3


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--frames", type=int, default=64)
    args = p.parse_args()
    encoders.deterministic(0, strict=False)
    radio, _ = encoders.load_radio("cuda")
    pol = ChainPolicy.load(pins.checkpoint(pins.START_CHECKPOINT), pins.SIGMA_MIN, "cuda")
    fr = frames(args.frames)
    n = len(fr["obs"])
    imgs = np.concatenate([fr[c] for c in pol.cameras])
    for _ in range(2):                                       # warm-up of each kernel family
        for name in ("fp32", "tf32", "bf16"):
            features(radio, imgs[:64], name, 64)
    ref, t_ref1 = features(radio, imgs, "fp32", 1)           # as serve.py: one image for each call
    res = {"frames": n, "cameras": pol.cameras, "gpu": torch.cuda.get_device_name(0),
           "reference": {"name": "fp32, batch 1", "ms_per_image": round(t_ref1, 3)}, "variants": {}}
    state = torch.from_numpy(pol.state(fr["obs"])).cuda()
    text = torch.from_numpy(fr["text"].astype(np.int64)).cuda()
    T, A = pol.T, pol.action_dim
    g = torch.Generator(device="cpu").manual_seed(0)
    noise = torch.randn(8, n, T + 1, A, generator=g).cuda()

    def actions(feat: np.ndarray, k: int = 0) -> np.ndarray:
        vis = torch.from_numpy(np.concatenate([feat[i * n:(i + 1) * n] for i in range(len(pol.cameras))], 1)).cuda()
        chain, _ = pol.sample(vis, text, state, noise[k])
        return chain[:, -1].cpu().numpy()

    a_ref = actions(ref)
    spread = np.stack([actions(ref, k) for k in range(8)]).std(axis=0)
    res["action_spread_over_8_noise_draws"] = {"mean": float(spread.mean()), "median": float(np.median(spread))}
    for name in ("fp32", "tf32", "bf16"):
        f, ms = features(radio, imgs, name, 64)
        rel = np.linalg.norm(f - ref, axis=1) / np.linalg.norm(ref, axis=1)
        da = np.abs(actions(f) - a_ref)
        res["variants"][name] = {"ms_per_image_batch64": round(ms, 3), "speedup_vs_reference": round(t_ref1 / ms, 2),
                                 "feature_rel_error_mean": float(rel.mean()), "feature_rel_error_max": float(rel.max()),
                                 "action_abs_diff_mean": float(da.mean()), "action_abs_diff_max": float(da.max())}
        print(f"[precision] {name}: {ms:.2f} ms/image (batch 64), feature rel. error mean {rel.mean():.2e} "
              f"max {rel.max():.2e}, action diff mean {da.mean():.2e} max {da.max():.2e} "
              f"(spread {spread.mean():.2e})", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
