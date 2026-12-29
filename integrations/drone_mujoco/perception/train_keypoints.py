"""Part 6, training: the gate-corner keypoint network and its sweep.

    python -m integrations.drone_mujoco.perception.train_keypoints data --data DIR --workers N
    python -m integrations.drone_mujoco.perception.train_keypoints worker --data DIR --out DIR --shard I --nshards N
    python -m integrations.drone_mujoco.perception.train_keypoints baseline --data DIR --out DIR
    python -m integrations.drone_mujoco.perception.train_keypoints summary --out DIR

The training entry point is `train(cfg, background=...)`: it builds (or reuses) the data with the given
background provider and trains one configuration. The whole dataset sits on the GPU as uint8; augmentation
runs on the GPU too, so no data loader limits the speed.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from integrations.drone_mujoco.perception import keypoint_data as kd
from integrations.drone_mujoco.perception import scenes
from integrations.drone_mujoco.perception.keypoint_net import KeypointNet, count_parameters, normalize
from shared.torch_profile import StepProfiler

TEST_SPLITS = ("test_iid", "shift_colour", "shift_light", "course")


@dataclasses.dataclass
class Config:
    name: str
    group: str = ""
    pretrained: bool = True
    n_train: int = 16000
    steps: int = 6000
    epochs: float | None = None  # if set: steps = epochs * n_train / batch
    batch: int = 64
    optimizer: str = "adamw"  # adamw | sgd
    lr: float = 1e-3
    lr_ref_batch: int | None = None  # linear scaling rule: lr * batch / lr_ref_batch
    weight_decay: float = 0.05
    schedule: str = "warmup_cosine"  # warmup_cosine | constant
    warmup_frac: float = 0.05
    aug: str = "full"  # none | photo | full | full_hue
    train_split: str = "train"  # train | train_near (other gates also near the target)
    eval_every: int = 200
    seed: int = 0

    def total_steps(self) -> int:
        if self.epochs is not None:
            return int(round(self.epochs * self.n_train / self.batch))
        return self.steps

    def effective_lr(self) -> float:
        return self.lr * (self.batch / self.lr_ref_batch if self.lr_ref_batch else 1.0)


# -------------------------------------------------------------------------------------------------- augmentation


def _affine(n: int, W: int, H: int, gen: torch.Generator, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Random similarity in pixels: out = A (in - c) + c + t. Returns theta for grid_sample and (A, b) in pixels."""
    s = torch.empty(n, device=device).uniform_(0.85, 1.15, generator=gen)
    a = torch.empty(n, device=device).uniform_(-10, 10, generator=gen) * math.pi / 180
    tx = torch.empty(n, device=device).uniform_(-0.08, 0.08, generator=gen) * W
    ty = torch.empty(n, device=device).uniform_(-0.08, 0.08, generator=gen) * H
    A = torch.stack([torch.stack([s * torch.cos(a), -s * torch.sin(a)], -1),
                     torch.stack([s * torch.sin(a), s * torch.cos(a)], -1)], -2)  # (n, 2, 2)
    c = torch.tensor([(W - 1) / 2, (H - 1) / 2], device=device)
    b = c + torch.stack([tx, ty], -1) - (A @ c)  # out = A in + b
    # grid_sample wants in = A^-1 (out - b) in normalized coordinates x_n = S u + o (align_corners=False)
    Ai = torch.linalg.inv(A)
    S = torch.diag(torch.tensor([2.0 / W, 2.0 / H], device=device))
    o = torch.tensor([1.0 / W - 1, 1.0 / H - 1], device=device)
    M = S @ Ai @ torch.linalg.inv(S)  # (n, 2, 2)
    t = -(M @ o) - (S @ Ai @ b.unsqueeze(-1)).squeeze(-1) + o
    theta = torch.cat([M, t.unsqueeze(-1)], -1)
    return theta, A, b


def _hue_rotate(x: torch.Tensor, deg: torch.Tensor) -> torch.Tensor:
    """Rotate the chroma of RGB images in YIQ space by deg (per image): a linear hue shift."""
    T = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=x.device)
    Ti = torch.linalg.inv(T)
    th = deg * math.pi / 180
    c, s = torch.cos(th), torch.sin(th)
    one, zero = torch.ones_like(c), torch.zeros_like(c)
    R = torch.stack([torch.stack([one, zero, zero], -1), torch.stack([zero, c, -s], -1),
                     torch.stack([zero, s, c], -1)], -2)  # (n, 3, 3)
    M = Ti @ R @ T
    return torch.einsum("nij,njhw->nihw", M, x)


def augment(x: torch.Tensor, kp: torch.Tensor, mode: str, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """x float (N, 3, H, W) in [0, 1]; kp (N, K, 2) pixels. Returns augmented copies."""
    if mode == "none":
        return x, kp
    n, _, H, W = x.shape
    dev = x.device
    if mode in ("full", "full_hue"):
        theta, A, b = _affine(n, W, H, gen, dev)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        kp = torch.einsum("nij,nkj->nki", A, kp) + b[:, None, :]
    u = lambda lo, hi: torch.empty(n, 1, 1, 1, device=dev).uniform_(lo, hi, generator=gen)
    x = x * u(0.7, 1.3)  # brightness
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * u(0.7, 1.3) + m  # contrast
    g = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = g + (x - g) * u(0.6, 1.4)  # saturation
    hue_max = 180.0 if mode == "full_hue" else 20.0
    x = _hue_rotate(x, torch.empty(n, device=dev).uniform_(-hue_max, hue_max, generator=gen))
    x = x + torch.randn(x.shape, device=dev, generator=gen) * u(0.0, 0.03)
    return x.clamp(0, 1), kp


# ---------------------------------------------------------------------------------------------------- metrics


def predict(model, images_u8: torch.Tensor, batch: int = 500) -> np.ndarray:
    """Corners for uint8 NHWC images, in eval mode; restores the mode of the model at the end."""
    was_training = model.training
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=images_u8.is_cuda):
        for i in range(0, len(images_u8), batch):
            x = normalize(images_u8[i : i + batch]).contiguous(memory_format=torch.channels_last)
            c, _ = model(x)
            out.append(c.float().cpu())
    model.train(was_training)
    return torch.cat(out).numpy()


def corner_errors(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Mean corner distance in pixels for each image."""
    return np.linalg.norm(pred - gt, axis=-1).mean(-1)


def pnp_errors(corners: np.ndarray, K: np.ndarray, R_true: np.ndarray, t_true: np.ndarray) -> dict:
    obj = scenes.GATE_CORNERS_LOCAL.astype(np.float64)
    rot, tr = [], []
    for c, R, t in zip(corners, R_true, t_true):
        try:
            ok, rv, tv = cv2.solvePnP(obj, c.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            ok = False
        if not ok:
            rot.append(180.0)
            tr.append(100.0)
            continue
        Re = cv2.Rodrigues(rv)[0]
        rot.append(float(np.degrees(np.arccos(np.clip((np.trace(Re.T @ R) - 1) / 2, -1, 1)))))
        tr.append(float(100 * np.linalg.norm(tv.ravel() - t) / np.linalg.norm(t)))
    rot, tr = np.array(rot), np.array(tr)
    ok = (rot < 5.0) & (tr < 10.0)
    return {"rot_err_deg_median": float(np.median(rot)), "t_err_pct_median": float(np.median(tr)),
            "pose_ok": int(ok.sum()), "n": int(len(ok)), "pose_ok_rate": float(ok.mean()),
            "pose_ok_ci95": wilson(int(ok.sum()), len(ok))}


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def bootstrap_mean_ci(a: np.ndarray, reps: int = 1000, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), (reps, len(a)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def split_metrics(pred: np.ndarray, d: dict) -> dict:
    e = corner_errors(pred, d["corners"])
    out = {"corner_err_px_mean": float(e.mean()), "corner_err_px_mean_ci95": bootstrap_mean_ci(e),
           "corner_err_px_median": float(np.median(e)), "corner_err_px_p90": float(np.percentile(e, 90)),
           "pck2": float((np.linalg.norm(pred - d["corners"], axis=-1) < 2).mean()),
           "pck5": float((np.linalg.norm(pred - d["corners"], axis=-1) < 5).mean())}
    out.update(pnp_errors(pred, d["K"], d["R"], d["t"]))
    return out


# ------------------------------------------------------------------------------------------------------ data


def images_sidecar(path: Path) -> Path:
    return path.with_name(path.stem + "_images.npy")


def load_split(path: Path) -> dict:
    """All arrays of a split. If NAME_images.npy exists next to it, the images come memory-mapped from it,
    so a process that uses the first n images reads only those."""
    z = np.load(path)
    side = images_sidecar(Path(path))
    out = {k: z[k] for k in z.files if not (k == "images" and side.exists())}
    if side.exists():
        out["images"] = np.load(side, mmap_mode="r")
    return out


def write_sidecar(path: Path) -> Path:
    side = images_sidecar(path)
    if not side.exists():
        tmp = side.with_suffix(".tmp.npy")
        np.save(tmp, np.load(path)["images"])
        tmp.rename(side)
    return side


def data_paths(data_dir: Path, background: kd.BackgroundProvider | None = None, workers: int = 8,
               train_size: int = 16000, near: bool = False) -> dict:
    """Paths of all splits (renders the missing ones). near: also the 16000-image train_near split."""
    sizes = kd.default_sizes(train_size) | ({"train_near": 16000} if near else {})
    return kd.build_all(data_dir, workers, background, sizes=sizes)


# ----------------------------------------------------------------------------------------------------- train


def lr_lambda(cfg: Config, total: int):
    warm = max(1, int(cfg.warmup_frac * total)) if cfg.schedule == "warmup_cosine" else 0

    def f(step: int) -> float:
        if cfg.schedule == "constant":
            return 1.0
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    return f


def train(cfg: Config, background: kd.BackgroundProvider | None = None, data_dir: Path | None = None,
          out_dir: Path | None = None, device: str = "cuda", workers: int = 8, splits: dict | None = None,
          profile_dir: Path | None = None) -> dict:
    """Train one configuration; returns its results (also written to out_dir/NAME.json).

    background: the provider of sky pixels for the randomized splits (default ProceduralBackground). The data
    is rendered once per provider name and cached in data_dir. profile_dir: write a torch.profiler trace, an
    operator table and a summary of 6 steps to this folder (shared/torch_profile.py).
    """
    data_dir = Path(data_dir or Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()
                    / "drone_mujoco" / "perception" / "data")
    if splits is None:
        paths = data_paths(data_dir, background, workers)
        splits = {k: load_split(p) for k, p in paths.items()}
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed)
    dev = torch.device(device)
    tr = splits[cfg.train_split]
    # up to 16000 images (2.4 GB) live on the GPU; a larger set stays in pinned host memory (9.4 MB per batch)
    on_gpu = cfg.n_train <= 16000 or dev.type != "cuda"
    X = torch.from_numpy(np.array(tr["images"][: cfg.n_train]))  # a copy: the memory map is read-only
    X = X.to(dev) if on_gpu else X.pin_memory()
    Y = torch.from_numpy(tr["corners"][: cfg.n_train]).to(dev)
    Xv = torch.from_numpy(splits["val"]["images"]).to(dev)
    Xte = X[: min(cfg.n_train, 1000)].to(dev)
    model = KeypointNet(cfg.pretrained).to(dev).to(memory_format=torch.channels_last)
    lr = cfg.effective_lr()
    if cfg.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=cfg.weight_decay)
    else:
        raise ValueError(cfg.optimizer)
    total = cfg.total_steps()
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg, total))
    curve, best, best_state, running = [], (float("inf"), -1), None, []
    t0 = time.time()
    H, W = X.shape[1:3]
    prof = StepProfiler(profile_dir or ".", enabled=profile_dir is not None)
    for step in range(total):
        with prof.region("batch"):
            idx = torch.randint(0, len(X), (cfg.batch,), device=dev, generator=gen)
            xb = X[idx] if on_gpu else X[idx.cpu()].to(dev, non_blocking=True)
        with prof.region("augment"):
            x = xb.permute(0, 3, 1, 2).float() / 255.0
            x, kp = augment(x, Y[idx], cfg.aug, gen)
            mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
            x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
        with prof.region("forward"), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pred, _ = model(x)
        valid = ((kp[..., 0] >= 0) & (kp[..., 0] <= W - 1) & (kp[..., 1] >= 0) & (kp[..., 1] <= H - 1)).float()
        loss = ((pred.float() - kp).abs().sum(-1) * valid).sum() / valid.sum().clamp(min=1) / 4.0
        opt.zero_grad(set_to_none=True)
        with prof.region("backward"):
            loss.backward()
        with prof.region("clip and optimizer"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
        prof.step()
        running.append(float(loss.detach()) if (step % 10 == 0) else None)
        if (step + 1) % cfg.eval_every == 0 or step + 1 == total:
            pv = predict(model, Xv)
            pt = predict(model, Xte)
            ev = float(corner_errors(pv, splits["val"]["corners"]).mean())
            et = float(corner_errors(pt, tr["corners"][: len(Xte)]).mean())
            rl = [r for r in running if r is not None]
            curve.append({"step": step + 1, "train_loss_aug": float(np.mean(rl)) if rl else float("nan"),
                          "train_err_px": et, "val_err_px": ev, "lr": float(sched.get_last_lr()[0])})
            running = []
            if not math.isfinite(ev):
                break
            if ev < best[0]:
                best = (ev, step + 1)
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    train_s = time.time() - t0
    t1 = time.time()
    prof.close()
    res = {"config": dataclasses.asdict(cfg), "total_steps": total, "effective_lr": lr, "train_s": train_s,
           "t_loop_unix": [t0, t1], "images_per_s": total * cfg.batch / train_s,
           "max_memory_reserved_gib": torch.cuda.max_memory_reserved(dev) / 2**30 if dev.type == "cuda" else 0.0,
           "params": count_parameters(model), "curve": curve, "best_val_err_px": best[0], "best_step": best[1],
           "final_val_err_px": curve[-1]["val_err_px"] if curve else float("nan"),
           "final_train_err_px": curve[-1]["train_err_px"] if curve else float("nan"),
           "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "background": kd.provider_name(background or kd.ProceduralBackground())}
    final_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    res["test"] = {}
    for tag, state in (("final", final_state), ("best_val", best_state)):
        if state is None:
            continue
        model.load_state_dict(state)
        res["test"][tag] = {}
        for s in TEST_SPLITS:
            p = predict(model, torch.from_numpy(splits[s]["images"]).to(dev))
            res["test"][tag][s] = split_metrics(p, splits[s])
    if out_dir is not None:
        out_dir = Path(out_dir)
        (out_dir / "runs").mkdir(parents=True, exist_ok=True)
        (out_dir / "runs" / f"{cfg.name}.json").write_text(json.dumps(res, indent=1))
        if best_state is not None:
            (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            torch.save({"config": dataclasses.asdict(cfg), "state_dict": best_state},
                       out_dir / "checkpoints" / f"{cfg.name}.pt")
    return res


# ----------------------------------------------------------------------------------------------------- sweep


def sweep_configs(seeds=(0, 1, 2)) -> list[Config]:
    cfgs = []
    for s in seeds:
        for n in (250, 1000, 4000, 16000):
            for pre in (True, False):
                cfgs.append(Config(name=f"size_n{n}_{'pre' if pre else 'scratch'}_s{s}", group="size",
                                   pretrained=pre, n_train=n, seed=s))
        for n in (250, 1000):
            for aug, wd, tag in (("none", 0.0, "none"), ("none", 0.05, "wd"), ("full", 0.0, "aug")):
                cfgs.append(Config(name=f"reg_n{n}_{tag}_s{s}", group="regularization", n_train=n, aug=aug,
                                   weight_decay=wd, seed=s))
        cfgs.append(Config(name=f"hue_n16000_fullhue_s{s}", group="hue", n_train=16000, aug="full_hue", seed=s))
        for optim, lr in (("adamw", 1e-3), ("sgd", 0.02)):
            for sch in ("constant", "warmup_cosine"):
                if optim == "adamw" and sch == "warmup_cosine":
                    continue  # the same as size_n4000_pre
                cfgs.append(Config(name=f"opt_{optim}_{sch}_s{s}", group="optimizer", n_train=4000, optimizer=optim,
                                   lr=lr, schedule=sch, seed=s, weight_decay=0.05 if optim == "adamw" else 1e-4))
    for s in seeds[:2]:
        for b in (32, 128, 512):
            for scaled in (True, False):
                if b == 128 and not scaled:
                    continue
                cfgs.append(Config(name=f"batch_b{b}_{'scaled' if scaled else 'fixed'}_s{s}", group="batch",
                                   n_train=4000, optimizer="sgd", lr=0.04, lr_ref_batch=128 if scaled else None,
                                   batch=b, epochs=96.0, weight_decay=1e-4, seed=s))
    return cfgs


def sweep_more(new_seeds=(3, 4)) -> list[Config]:
    """Follow-up set (more data, more seeds): the size group at 64000 images (seeds 0 to 4) and seeds 3 and 4
    for every size. The runs use the 64000-image train split; its first n samples have the labels of the
    16000-image split (see keypoint_data.default_sizes)."""
    cfgs = []
    for s in (0, 1, 2) + tuple(new_seeds):
        for n in (250, 1000, 4000, 16000, 64000):
            if n != 64000 and s not in new_seeds:
                continue
            for pre in (True, False):
                cfgs.append(Config(name=f"size_n{n}_{'pre' if pre else 'scratch'}_s{s}", group="size",
                                   pretrained=pre, n_train=n, seed=s))
    return cfgs


def sweep_near(seeds=(0, 1, 2, 3, 4)) -> list[Config]:
    """Third set: (1) the near-distractor fix, pre and scratch at 16000 images, 5 seeds; (2) more seeds for the
    other groups of the main set, so that each has 5 seeds (0 to 4)."""
    cfgs = [Config(name=f"near_n16000_{'pre' if pre else 'scratch'}_s{s}", group="near", pretrained=pre,
                   train_split="train_near", seed=s) for s in seeds for pre in (True, False)]
    base = {c.name.rsplit("_s", 1)[0]: c for c in sweep_configs(seeds=(0,)) if c.group != "size"}
    for k, c in base.items():
        for s in ((2, 3, 4) if c.group == "batch" else (3, 4)):  # the main set has seeds 0, 1 (batch) or 0 to 2
            cfgs.append(dataclasses.replace(c, name=f"{k}_s{s}", seed=s))
    return cfgs


def bench_summary(d: Path, ngpu: int) -> dict:
    """Throughput (images/s per GPU) and peak memory of each bench setting; picks the best setting.

    Throughput: all images of the processes of one GPU / (last loop end - first loop start). A setting within
    3 % of the best one with fewer processes wins.
    """
    import re

    rows = []
    for mem in sorted(d.glob("mem_*.csv")):
        n, mps = re.match(r"mem_(\d+)_(on|off)", mem.stem).groups()
        recs = [json.loads(line[6:]) for f in d.glob(f"log_{n}_{mps}_*.txt")
                for line in f.read_text().splitlines() if line.startswith("BENCH ")]
        per_gpu = []
        for g in range(ngpu):
            rs = [r for r in recs if r["shard"] % ngpu == g]
            if len(rs) != int(n):
                continue
            t0, t1 = min(r["t_loop_unix"][0] for r in rs), max(r["t_loop_unix"][1] for r in rs)
            per_gpu.append(sum(r["steps"] * r["batch"] for r in rs) / (t1 - t0))
        peak, total = {}, {}
        for line in mem.read_text().splitlines():
            try:
                i, used, tot = [int(v) for v in line.split(",")]
            except ValueError:
                continue
            peak[i] = max(peak.get(i, 0), used)
            total[i] = tot
        if per_gpu:
            rows.append({"processes_per_gpu": int(n), "mps": mps, "gpus_measured": len(per_gpu),
                         "images_per_s_per_gpu": float(np.mean(per_gpu)),
                         "images_per_s_per_gpu_min_max": [float(min(per_gpu)), float(max(per_gpu))],
                         "peak_memory_mib_mean": float(np.mean(list(peak.values()))) if peak else None,
                         "memory_total_mib": max(total.values()) if total else None})
    rows.sort(key=lambda r: -r["images_per_s_per_gpu"])
    best = rows[0]
    for r in rows:
        if r["images_per_s_per_gpu"] >= 0.97 * rows[0]["images_per_s_per_gpu"] and \
                r["processes_per_gpu"] < best["processes_per_gpu"]:
            best = r
    res = {"settings": rows, "chosen": best}
    (d / "bench.json").write_text(json.dumps(res, indent=1))
    (d / "summary.txt").write_text("".join(
        f"{r['processes_per_gpu']:3d} per GPU, MPS {r['mps']:3s}: {r['images_per_s_per_gpu']:7.0f} images/s per GPU, "
        f"peak memory {r['peak_memory_mib_mean']:.0f} of {r['memory_total_mib']} MiB\n" for r in rows))
    return res


def cost(cfg: Config) -> float:
    return cfg.total_steps() * cfg.batch


def shard(cfgs: list[Config], i: int, n: int) -> list[Config]:
    """Longest-processing-time assignment of the configurations to n workers; returns worker i's list."""
    loads = [0.0] * n
    out = [[] for _ in range(n)]
    for c in sorted(cfgs, key=cost, reverse=True):
        k = int(np.argmin(loads))
        loads[k] += cost(c)
        out[k].append(c)
    return out[i]


def classical_baseline(data_dir: Path, out: Path, background=None) -> dict:
    """The colour + contour detector of gate_pose.py on the same test splits, with the true gate hue (oracle)."""
    from integrations.drone_mujoco.perception import gate_pose

    paths = data_paths(data_dir, background)
    res = {}
    for s in TEST_SPLITS:
        d = load_split(paths[s])
        preds, found = [], []
        for img, hue in zip(d["images"], d["hue"]):
            q = gate_pose.detect_gate(img, float(hue), min_area=20.0)
            found.append(q is not None)
            preds.append(q if q is not None else np.full((4, 2), np.nan))
        preds, found = np.array(preds), np.array(found)
        m = {"detected": int(found.sum()), "images": len(found), "detect_ci95": wilson(int(found.sum()), len(found))}
        if found.any():
            sub = {k: (v[found] if isinstance(v, np.ndarray) and len(v) == len(found) else v) for k, v in d.items()}
            m.update(split_metrics(preds[found], sub))
            # count a missed detection as a failed pose for the rate over all images
            m["n_detected"] = m.pop("n")
            m["pose_ok_rate_all"] = m["pose_ok"] / len(found)
            m["pose_ok_all_ci95"] = wilson(m["pose_ok"], len(found))
        res[s] = m
    out.mkdir(parents=True, exist_ok=True)
    (out / "classical_baseline.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "worker", "baseline", "list", "bench", "bench-summary"])
    ap.add_argument("--set", choices=["main", "more", "near"], default="main", help="configuration set")
    ap.add_argument("--train-size", type=int, default=16000, help="images in the train split")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--only", type=str, default="", help="comma-separated configuration names")
    ap.add_argument("--steps", type=int, default=None, help="override the steps (smoke test)")
    ap.add_argument("--profile", type=Path, default=None, help="bench: profile 6 steps into this folder")
    args = ap.parse_args()
    if args.cmd == "data":
        paths = data_paths(args.data, workers=args.workers, train_size=args.train_size, near=args.set == "near")
        write_sidecar(paths["train"])
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=1))
        return
    if args.cmd == "bench-summary":
        b = bench_summary(args.out, args.nshards)["chosen"]
        print(b["processes_per_gpu"], b["mps"])
        return
    if args.cmd == "bench":  # throughput of one process among several on a GPU: no output files
        paths = data_paths(args.data, workers=4, train_size=args.train_size)
        splits = {k: load_split(p) for k, p in paths.items()}
        c = Config(name=f"bench_{args.shard}", n_train=16000, steps=args.steps or 300, eval_every=10**9,
                   seed=args.shard)
        r = train(c, data_dir=args.data, splits=splits, profile_dir=args.profile)
        print("BENCH " + json.dumps({"shard": args.shard, "t_loop_unix": r["t_loop_unix"], "steps": c.steps,
                                     "batch": c.batch, "images_per_s": r["images_per_s"],
                                     "max_memory_reserved_gib": r["max_memory_reserved_gib"]}), flush=True)
        return
    if args.cmd == "baseline":
        print(json.dumps(classical_baseline(args.data, args.out), indent=1))
        return
    cfgs = {"main": sweep_configs, "more": sweep_more, "near": sweep_near}[args.set]()
    if args.only:
        names = set(args.only.split(","))
        cfgs = [c for c in cfgs if c.name in names]
    if args.cmd == "list":
        for c in cfgs:
            print(c.name, c.total_steps(), c.effective_lr())
        print(len(cfgs), "configurations")
        return
    mine = shard(cfgs, args.shard, args.nshards)
    paths = data_paths(args.data, workers=4, train_size=args.train_size, near=args.set == "near")
    splits = {k: load_split(p) for k, p in paths.items()}
    for c in mine:
        if args.steps:
            c.steps, c.epochs, c.eval_every = args.steps, None, max(1, args.steps // 4)
        if args.out and (args.out / "runs" / f"{c.name}.json").exists():
            print(f"[worker {args.shard}] skip {c.name}: done", flush=True)
            continue
        t0 = time.time()
        r = train(c, data_dir=args.data, out_dir=args.out, splits=splits)
        print(f"[worker {args.shard}] {c.name}: best val {r['best_val_err_px']:.2f} px at {r['best_step']}, "
              f"test_iid {r['test']['best_val']['test_iid']['corner_err_px_mean']:.2f} px, "
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
