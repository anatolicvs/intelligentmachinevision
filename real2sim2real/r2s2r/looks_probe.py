"""Are random looks worth their rendering time? A small network finds the target in the image, under looks it never saw.

    python -m real2sim2real.r2s2r.looks_probe render --scene SCENE --out DIR      # environment core
    python -m real2sim2real.r2s2r.looks_probe train --data DIR                    # an environment with PyTorch, one GPU

Three training sets, the same layouts, the same number of images and of steps:
    clean      the scene as built
    pixels     the clean images with random brightness, gain and noise: costs no rendering
    looks      30 % clean, 70 % sample_look()
Three test sets with new layouts: clean, train looks, held-out looks (furniture hues and colored light outside training).
This measures perception on one scene. It says nothing about the success of a policy.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
SETS = {"clean": ("clean", 0), "looks": ("train", 0), "test_clean": ("clean", 10**6), "test_train": ("train", 10**6),
        "test_ood": ("ood", 10**6)}  # look split, first layout seed
_W: dict = {}


def _init(rdir: str) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from . import relook as L
    task = L.T.Task.from_json(json.loads((Path(rdir) / "task.json").read_text()))
    env = L.PhysicsOnly(Path(rdir) / task.raw["scene_xml"], task)
    _W.update(env=env, looks=L.Looks(env.m, [task.support], ("exterior",)), L=L)


def _layout(args):
    """One layout: the target position and one image per set."""
    seed, sets = args
    env, looks, L = _W["env"], _W["looks"], _W["L"]
    env.reset(seed, True)
    xy = env.d.body(env.task.target).xpos[:2].copy()
    images = []
    for name in sets:
        look = L.sample_look(np.random.default_rng([7, seed]), SETS[name][0])
        if name == "test_train" and look["split"] == "clean":  # this test set holds changed looks only
            look = next(x for k in range(99) if (x := L.sample_look(np.random.default_rng([7, seed, k])))["split"] != "clean")
        looks.set(look)
        images.append(looks.draw(env.d.qpos.copy())[0])
    return xy, images


def render(a) -> None:
    from ..core.bundle import SceneBundle
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    rdir = SceneBundle(a.scene).stage_dir("robot", "robot.tidybot")
    a.out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(str(rdir),)) as pool:
        for sets, first, n in ((("clean", "looks"), 0, a.train), (("test_clean", "test_train", "test_ood"), 10**6, a.test)):
            got = pool.map(_layout, [(first + i, sets) for i in range(n)], chunksize=8)
            xy = np.array([g[0] for g in got])
            for k, s in enumerate(sets):
                np.savez(a.out / f"{s}.npz", image=np.array([g[1][k] for g in got]), xy=xy)


def train(a) -> None:
    import torch
    from torch import nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    def load(name):
        z = np.load(a.data / f"{name}.npz")
        return torch.from_numpy(z["image"]).to(dev).permute(0, 3, 1, 2), torch.from_numpy(z["xy"]).float().to(dev)
    data = {s: load(s) for s in SETS}
    mean, std = data["clean"][1].mean(0), data["clean"][1].std(0)

    def net():
        layers, c = [], 3
        for w in (32, 64, 128, 128, 128):
            layers += [nn.Conv2d(c, w, 3, 2, 1), nn.GroupNorm(8, w), nn.ReLU()]
            c = w
        return nn.Sequential(*layers, nn.Flatten(), nn.LazyLinear(256), nn.ReLU(), nn.Linear(256, 2)).to(dev)

    def augment(x):
        n = len(x)
        ev, gain = torch.rand(n, 1, 1, 1, device=dev) * 1.6 - 0.8, 1 + (torch.rand(n, 3, 1, 1, device=dev) - 0.5) * 0.6
        return (x * 2 ** ev * gain + torch.randn_like(x) * 0.02).clamp(0, 1)

    rows = []
    for arm in ("clean", "pixels", "looks"):
        x, y = data["looks" if arm == "looks" else "clean"]
        for seed in range(a.seeds):
            torch.manual_seed(seed)
            f = net()
            f(x[:2].float() / 255)
            opt = torch.optim.AdamW(f.parameters(), 1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps)
            for _ in range(a.steps):
                i = torch.randint(len(x), (128,), device=dev)
                b = x[i].float() / 255
                loss = nn.functional.smooth_l1_loss(f(augment(b) if arm == "pixels" else b), (y[i] - mean) / std)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            f.eval()
            with torch.no_grad():
                for s in ("test_clean", "test_train", "test_ood"):
                    e = (torch.cat([f(c.float() / 255) for c in data[s][0].split(256)]) * std + mean - data[s][1]).norm(dim=1) * 1000
                    rows.append({"training": arm, "seed": seed, "test": s, "median_mm": float(e.median()),
                                 "p90_mm": float(e.quantile(0.9)), "within_20_mm": float((e < 20).float().mean())})
            print(arm, "seed", seed, "done", flush=True)
    base = (data["test_clean"][1] - mean).norm(dim=1).median() * 1000
    r = {"train_layouts": len(data["clean"][0]), "test_layouts": len(data["test_clean"][0]), "steps": a.steps,
         "always_guess_the_mean_median_mm": float(base), "rows": rows}
    (RESULTS / "r2s2r_looks_probe.json").write_text(json.dumps(r, indent=1) + "\n")
    print("guess the mean", round(float(base), 1))
    for arm in ("clean", "pixels", "looks"):
        for s in ("test_clean", "test_train", "test_ood"):
            v = [q["median_mm"] for q in rows if q["training"] == arm and q["test"] == s]
            w = [q["within_20_mm"] for q in rows if q["training"] == arm and q["test"] == s]
            print(f"{arm:7s} {s:11s} median {np.mean(v):6.1f} mm  ({min(v):.1f} to {max(v):.1f})  within 20 mm {np.mean(w):.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--scene", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--train", type=int, default=3000)
    r.add_argument("--test", type=int, default=500)
    r.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--steps", type=int, default=1500)
    t.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(argv)
    (render if a.cmd == "render" else train)(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
