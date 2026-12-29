"""Proof: gate-corner keypoint training with AnySplat backgrounds against the procedural backgrounds.

The perception lesson (integrations/drone_mujoco/perception/keypoint_data.py) replaces the sky pixels of each
training render by a background image. Default: ProceduralBackground (gradients, polygons, lines). Here a
BankBackground (background.py) gives renders of real indoor scenes, reconstructed by AnySplat from the
Eyeful Tower images (MIT): apartment, kitchen and raf_furnishedroom for training, workshop held out.

Two arms, same everything else (perception defaults of Config, --seeds seeds each, default 3):
* `procedural`: train and validation data with ProceduralBackground;
* `anysplat`: train and validation data with the AnySplat bank of the three training scenes.
Each best-validation checkpoint is tested on four sets of 2000 (course: 1000) images from the same
distribution and the same split seed. The two bank sets have the same gate poses and lights (both banks
draw the same random numbers); the procedural set has other poses, because ProceduralBackground draws
more random numbers from the shared generator:
* `test_procedural`: test_iid with ProceduralBackground;
* `test_anysplat_train`: test_iid with the training-scene bank (the AnySplat arm sees these scenes);
* `test_anysplat_heldout`: test_iid with the workshop bank (no arm saw this scene);
* `course`: the plain course, MuJoCo sky (no replacement).
The metric is the mean corner error in pixels; intervals: t over the seeds, Welch t for the difference.

Usage (pixi env pora, from the repository root):
    python -m integrations.anysplat.background_proof data --banks DIR --data DIR --workers 32
    python -m integrations.anysplat.background_proof train --banks DIR --data DIR --out DIR --shard 0 --nshards 4
    python -m integrations.anysplat.background_proof summary --data DIR --out DIR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from integrations.anysplat.background import BankBackground

ARMS = ("procedural", "anysplat")
SEEDS = (0, 1, 2)
SIZES = {"train": 16000, "val": 1000, "test_iid": 2000, "course": 1000}


def providers(banks: Path) -> dict:
    from integrations.drone_mujoco.perception import keypoint_data as kd

    return {"procedural": kd.ProceduralBackground(),
            "anysplat": BankBackground(banks / "bank_train.npz", name="anysplat_eyeful3"),
            "heldout": BankBackground(banks / "bank_heldout.npz", name="anysplat_workshop")}


def build(banks: Path, data: Path, workers: int, sizes: dict = SIZES) -> dict:
    from integrations.drone_mujoco.perception import keypoint_data as kd

    p = providers(banks)
    paths = {}
    for arm in ARMS:
        for split in ("train", "val", "test_iid"):
            paths[f"{arm}/{split}"] = kd.build_split(split, sizes[split], data, workers, p[arm])
    paths["heldout/test_iid"] = kd.build_split("test_iid", sizes["test_iid"], data, workers, p["heldout"])
    paths["course"] = kd.build_split("course", sizes["course"], data, workers, p["procedural"])
    return paths


def test_sets(paths: dict) -> dict:
    return {"test_procedural": paths["procedural/test_iid"], "test_anysplat_train": paths["anysplat/test_iid"],
            "test_anysplat_heldout": paths["heldout/test_iid"], "course": paths["course"]}


def train_shard(banks: Path, data: Path, out: Path, shard: int, nshards: int, steps: int | None,
                sizes: dict = SIZES, seeds=SEEDS) -> None:
    import torch

    from integrations.drone_mujoco.perception import train_keypoints as tk
    from integrations.drone_mujoco.perception.keypoint_net import KeypointNet

    paths = build(banks, data, workers=4, sizes=sizes)
    runs = [(arm, s) for s in seeds for arm in ARMS][shard::nshards]  # both arms of a seed on different shards
    tests = {k: tk.load_split(v) for k, v in test_sets(paths).items()}
    for arm, seed in runs:
        name = f"bg_{arm}_s{seed}"
        if (out / "eval" / f"{name}.json").exists():
            continue
        cfg = tk.Config(name=name, group="anysplat_background", seed=seed,
                        n_train=min(tk.Config.n_train, sizes["train"]))
        if steps:
            cfg.steps, cfg.eval_every = steps, max(1, steps // 4)
        splits = {"train": tk.load_split(paths[f"{arm}/train"]), "val": tk.load_split(paths[f"{arm}/val"]),
                  "test_iid": tk.load_split(paths[f"{arm}/test_iid"]),
                  "shift_colour": tests["test_anysplat_heldout"], "shift_light": tests["test_procedural"],
                  "course": tests["course"]}
        t0 = time.time()
        res = tk.train(cfg, data_dir=data, out_dir=out, splits=splits)
        model = KeypointNet(False).cuda().to(memory_format=torch.channels_last)
        ck = torch.load(out / "checkpoints" / f"{name}.pt", map_location="cuda", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        ev = {"arm": arm, "seed": seed, "train_s": res["train_s"], "wall_s": time.time() - t0,
              "best_val_err_px": res["best_val_err_px"], "best_step": res["best_step"], "tests": {}}
        for k, sp in tests.items():
            pred = tk.predict(model, torch.from_numpy(sp["images"]).cuda())
            err = tk.corner_errors(pred, sp["corners"])
            ev["tests"][k] = {"mean_px": float(err.mean()), "median_px": float(np.median(err)),
                              "p90_px": float(np.percentile(err, 90)), "n": int(len(err))}
        (out / "eval").mkdir(parents=True, exist_ok=True)
        (out / "eval" / f"{name}.json").write_text(json.dumps(ev, indent=1))
        print(json.dumps({"run": name, **{k: round(v["mean_px"], 2) for k, v in ev["tests"].items()}}), flush=True)


def summary(out: Path) -> dict:
    from scipy import stats

    rows = [json.loads(p.read_text()) for p in sorted((out / "eval").glob("bg_*.json"))]
    table = {}
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        table[arm] = {"seeds": len(rs)}
        for k in ("test_procedural", "test_anysplat_train", "test_anysplat_heldout", "course"):
            v = np.array([r["tests"][k]["mean_px"] for r in rs])
            if len(v) == 0:
                continue
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
            table[arm][k] = {"mean_px": float(v.mean()), "ci95": [float(v.mean() - h), float(v.mean() + h)],
                             "per_seed": v.round(3).tolist()}
    # anysplat - procedural per test set: Welch t interval (the arms share no data, so no pairing)
    diff = {}
    for k in ("test_procedural", "test_anysplat_train", "test_anysplat_heldout", "course"):
        a = np.array([r["tests"][k]["mean_px"] for r in rows if r["arm"] == "anysplat"])
        b = np.array([r["tests"][k]["mean_px"] for r in rows if r["arm"] == "procedural"])
        if len(a) > 1 and len(b) > 1:
            va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
            dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
            h = stats.t.ppf(0.975, dof) * np.sqrt(va + vb)
            m = float(a.mean() - b.mean())
            diff[k] = {"mean_px": m, "ci95": [m - h, m + h], "welch_dof": float(dof)}
    table["anysplat_minus_procedural"] = diff
    (out / "summary.json").write_text(json.dumps(table, indent=1))
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["data", "train", "summary"])
    ap.add_argument("--banks", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--steps", type=int, default=None, help="override the training steps (smoke test)")
    ap.add_argument("--small", action="store_true", help="200 images per split (smoke test)")
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help="seeds 0 .. N-1 per arm")
    a = ap.parse_args()
    sizes = {k: 200 for k in SIZES} if a.small else SIZES
    if a.cmd == "data":
        print(json.dumps({k: str(v) for k, v in build(a.banks, a.data, a.workers, sizes).items()}, indent=1))
    elif a.cmd == "train":
        train_shard(a.banks, a.data, a.out, a.shard, a.nshards, a.steps, sizes, seeds=tuple(range(a.seeds)))
    else:
        print(json.dumps(summary(a.out), indent=1))


if __name__ == "__main__":
    main()
