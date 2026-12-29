"""Behaviour cloning of the policy on one data source (ours). GPU side.

  python -m imitation_learning.robosplat.train --source gen_full --n 200 --seed 0

Sources (pins.SOURCES):
  one_2d    the one source demonstration (MuJoCo images) with 2D augmentation (shift, rotation, scale, colour)
  gen_pose  N generated demonstrations, splat images, cube pose changes only
  gen_full  N generated demonstrations, splat images, cube pose + lighting, camera and table edits
  real      N expert demonstrations, MuJoCo images (the upper reference: what RoboSplat replaces)
  real_2d   the same with 2D augmentation
  mix       N/2 real + N/2 gen_full
Every source trains the same network for the same number of steps with the same batch (pins.TRAIN).
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import pins
from .policy import Policy, save


def episode_files(source: str, n: int) -> list:
    def first(folder, k):
        files = sorted(pins.path("data", folder).glob("ep_*.npz"))
        if folder.startswith("gen_"):
            order = json.loads(pins.path("data", "gen_plan", "summary.json").read_text())["kept"]
            rank = {i: r for r, i in enumerate(order)}
            files = sorted(files, key=lambda f: rank.get(int(f.stem[3:]), 10**9))
        if len(files) < k:
            raise SystemExit(f"{folder}: {len(files)} episodes, {k} needed")
        return files[:k]
    if source == "one_2d":
        return [pins.path("data", "source", "ep_0000.npz")]
    if source in ("gen_pose", "gen_full"):
        return first(source, n)
    if source in ("real", "real_2d"):
        return first("real", n)
    if source == "mix":
        return first("real", n // 2) + first("gen_full", n - n // 2)
    raise ValueError(source)


def load_data(files: list, device: str) -> dict:
    """All frames on the GPU: images uint8 (T, C, H, W, 3), q (T, 6), action chunks (T, CHUNK, 6)."""
    imgs, qs, chunks = [], [], []
    for f in files:
        ep = np.load(f)
        a = ep["action"]
        n = len(a)
        idx = np.minimum(np.arange(n)[:, None] + np.arange(pins.CHUNK)[None], n - 1)
        chunks.append(a[idx])
        qs.append(ep["q"])
        imgs.append(np.stack([ep[f"img_{c}"] for c in pins.CAMERAS], 1))
    return {"img": torch.as_tensor(np.concatenate(imgs), device=device),
            "q": torch.as_tensor(np.concatenate(qs), dtype=torch.float32, device=device),
            "act": torch.as_tensor(np.concatenate(chunks), dtype=torch.float32, device=device)}


def augment_2d(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Image-space augmentation of (B, 3, H, W) in [0, 1]: rotation +-5 deg, scale 0.9-1.1, shift +-8 px of 128,
    brightness, contrast and saturation x0.6-1.4, channel gains x0.8-1.2."""
    B, dev = x.shape[0], x.device

    def u(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=gen, device=dev)
    ang = u(-math.radians(5), math.radians(5), B)
    sc = u(0.9, 1.1, B)
    t = u(-0.125, 0.125, B, 2)
    theta = torch.stack([torch.stack([ang.cos() / sc, -ang.sin() / sc, t[:, 0]], 1),
                         torch.stack([ang.sin() / sc, ang.cos() / sc, t[:, 1]], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="reflection",
                      align_corners=False)
    x = x * u(0.6, 1.4, B, 1, 1, 1)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * u(0.6, 1.4, B, 1, 1, 1) + m
    g = x.mean(1, keepdim=True)
    x = (x - g) * u(0.6, 1.4, B, 1, 1, 1) + g
    return (x * u(0.8, 1.2, B, 3, 1, 1)).clamp(0, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=pins.SOURCES, required=True)
    ap.add_argument("--n", type=int, default=pins.N_DEMOS, help="demonstrations (ignored by one_2d)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=pins.TRAIN["steps"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = dict(pins.TRAIN, steps=a.steps)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    files = episode_files(a.source, a.n)
    data = load_data(files, dev)
    T = len(data["q"])
    aug = a.source.endswith("_2d")
    pol = Policy().to(dev)
    # bfloat16 autocast where the GPU has bfloat16 units (A100, L40S, H100, H200); float32 elsewhere (V100).
    amp = torch.cuda.is_bf16_supported(including_emulation=False)
    flat = data["act"].reshape(-1, 6)
    pol.q_mean.copy_(data["q"].mean(0))
    pol.q_std.copy_(data["q"].std(0).clamp_min(1e-3))
    pol.a_mean.copy_(flat.mean(0))
    pol.a_std.copy_(flat.std(0).clamp_min(1e-3))
    a_norm = (data["act"] - pol.a_mean) / pol.a_std
    opt = torch.optim.AdamW(pol.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["warmup"]) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / cfg["steps"]))))
    t0, log = time.time(), []
    for step in range(cfg["steps"]):
        idx = torch.randint(T, (cfg["batch"],), generator=gen, device=dev)
        imgs = []
        for c in range(len(pins.CAMERAS)):
            x = data["img"][idx, c].permute(0, 3, 1, 2).float().div_(255.0)
            if aug:
                x = augment_2d(x, gen)
            imgs.append(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            pred = pol(imgs, data["q"][idx])
        loss = F.mse_loss(pred.float(), a_norm[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == cfg["steps"] - 1:
            log.append({"step": step, "loss": float(loss), "s": round(time.time() - t0, 1)})
            print(f"[train] {a.source} n{a.n} s{a.seed} step {step} loss {loss.item():.4f} {time.time() - t0:.0f} s",
                  flush=True)
    secs = time.time() - t0
    out = a.out or str(pins.path("runs", f"{a.source}_n{a.n}_s{a.seed}"))
    import pathlib
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"source": a.source, "n": a.n if a.source != "one_2d" else 1, "seed": a.seed, "episodes": len(files),
            "frames": T, "augment_2d": aug, "train": cfg, "bf16": amp, "seconds": round(secs, 1),
            "samples_per_s": cfg["steps"] * cfg["batch"] / secs,
            "max_mem_gib": torch.cuda.max_memory_allocated() / 2**30, "gpu": torch.cuda.get_device_name(0),
            "final_loss": log[-1]["loss"], "log": log}
    save(pol.float(), out / "policy.pt", meta)
    (out / "train.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[train] done {out.name}: {secs:.0f} s, {meta['samples_per_s']:.0f} samples/s, "
          f"{meta['max_mem_gib']:.1f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
