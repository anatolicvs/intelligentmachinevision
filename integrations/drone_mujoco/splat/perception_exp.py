"""Perception experiment of the splat lesson (README section 5): does a real-scene splat background help the
gate-corner network on a real scene that it never saw?

The training function is the one of the perception lesson: perception/train_keypoints.train(cfg, background=...),
with its default configuration (ResNet-18 keypoint network, 16 000 images, 6000 steps, full augmentation).
Four training conditions; only the background changes:

  sky            MuJoCo course render, skybox kept (keypoint_data.KeepSky)                     plain MuJoCo
  procedural     sky pixels replaced by random gradients, noise and polygons (the lesson default) random textures
  splat_garden   sky pixels replaced by views of the garden splat (providers.SplatBank)          splat, scene A
  hybrid_garden  the gate composited by depth into the garden splat (perception_data.py hybrid)  splat, scene A

Test sets (scene B = room, never used in training):
  sky_room       the test_iid views of the lesson, sky pixels replaced by room splat views (as splat_garden)
  hybrid_room    the gate composited by depth into the room splat (as hybrid_garden)
  hybrid_garden  held-out garden capture views (every 8th camera), composited as hybrid_garden
  course         the plain course of the lesson (no randomization)

Usage (repository root, the perception venv; see slurms/drone_splat_exp.sh):
  python -m integrations.drone_mujoco.splat.perception_exp data --root ROOT --workers 32
  python -m integrations.drone_mujoco.splat.perception_exp worker --root ROOT --shard 0 --nshards 4
  python -m integrations.drone_mujoco.splat.perception_exp summary --root ROOT --out results/perception_splat.json
ROOT holds bank_*.npy and hybrid_*.npz of perception_data.py and receives data/, runs/, checkpoints/.
"""

from __future__ import annotations

import argparse
import json
import sys
import math
import os
import time
from pathlib import Path

import numpy as np

CONDITIONS = ("sky", "procedural", "splat_garden", "hybrid_garden")
SEEDS = tuple(range(10))  # 10 seeds: the owner's GPU rule asks for more data; 3 seeds gave wide t intervals
EXTRA_TESTS = ("sky_room", "hybrid_room", "hybrid_garden", "course")
METRICS = ("corner_err_px_mean", "corner_err_px_median", "pck5", "rot_err_deg_median", "t_err_pct_median",
           "pose_ok_rate")


def provider(cond: str, root: Path):
    from integrations.drone_mujoco.perception import keypoint_data as kd
    from integrations.drone_mujoco.splat.providers import SplatBank

    return {"sky": lambda: kd.KeepSky(), "procedural": lambda: kd.ProceduralBackground(),
            "splat_garden": lambda: SplatBank(root / "bank_garden.npy", "splat_garden"),
            "splat_room": lambda: SplatBank(root / "bank_room.npy", "splat_room"),
            "hybrid_garden": lambda: kd.ProceduralBackground()}[cond]()


DATA_PARTS = ("sky", "procedural", "splat_garden", "sky_room")


def build_data(root: Path, workers: int, parts=DATA_PARTS) -> None:
    """The lesson splits for each background; "sky_room" is the test_iid split with room splat views as sky.

    Each part is independent, so a job can render the parts at the same time, one GPU (EGL device) each.
    """
    from integrations.drone_mujoco.perception import keypoint_data as kd

    for part in parts:
        if part == "sky_room":
            kd.build_split("test_iid", kd.default_sizes()["test_iid"], root / "data", workers,
                           provider("splat_room", root))
        else:
            kd.build_all(root / "data", workers, provider(part, root))


def load(path: Path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def splits_for(cond: str, root: Path) -> dict:
    from integrations.drone_mujoco.perception import keypoint_data as kd

    sizes = kd.default_sizes()
    name = "procedural" if cond == "hybrid_garden" else cond
    sp = {s: load(root / "data" / f"{s}_{n}_{name}.npz") for s, n in sizes.items()}
    if cond == "hybrid_garden":
        sp["train"] = load(root / "hybrid_garden_train.npz")
        sp["val"] = load(root / "hybrid_garden_val.npz")
    return sp


def extra_tests(root: Path) -> dict:
    from integrations.drone_mujoco.perception import keypoint_data as kd

    n = kd.default_sizes()
    return {"sky_room": load(root / "data" / f"test_iid_{n['test_iid']}_splat_room.npz"),
            "hybrid_room": load(root / "hybrid_room_test.npz"),
            "hybrid_garden": load(root / "hybrid_garden_test.npz"),
            "course": load(root / "data" / f"course_{n['course']}_sky.npz")}


def worker(root: Path, shard: int, nshards: int, steps: int | None) -> None:
    import torch

    from integrations.drone_mujoco.perception import train_keypoints as tk
    from integrations.drone_mujoco.perception.keypoint_net import KeypointNet

    jobs = [(c, s) for s in SEEDS for c in CONDITIONS][shard::nshards]
    tests = extra_tests(root)
    for cond, seed in jobs:
        name = f"{cond}_s{seed}"
        if (root / "runs" / f"{name}.json").exists() and steps is None:
            continue
        cfg = tk.Config(name=name, group="splat", seed=seed)
        if steps is not None:
            cfg.steps = steps
        t0 = time.time()
        res = tk.train(cfg, background=provider(cond, root), data_dir=root / "data", out_dir=root,
                       splits=splits_for(cond, root))
        res["condition"] = cond
        ck = torch.load(root / "checkpoints" / f"{name}.pt", map_location="cuda", weights_only=False)
        model = KeypointNet(cfg.pretrained).cuda().to(memory_format=torch.channels_last)
        model.load_state_dict(ck["state_dict"])
        res["splat_tests"] = {}
        for t, d in tests.items():
            p = tk.predict(model, torch.from_numpy(d["images"]).cuda())
            res["splat_tests"][t] = tk.split_metrics(p, d)
        res["wall_s"] = time.time() - t0
        (root / "runs" / f"{name}.json").write_text(json.dumps(res, indent=1))
        print(f"{name}: " + "  ".join(f"{t} {m['corner_err_px_mean']:.2f}px ok {m['pose_ok_rate']:.2f}"
                                      for t, m in res["splat_tests"].items()), flush=True)


def calib_one(root: Path, name: str, steps: int, seed: int) -> None:
    """One short training run of the procedural condition, for the calibration of processes per GPU."""
    import torch

    from integrations.drone_mujoco.perception import train_keypoints as tk

    cfg = tk.Config(name=name, group="calib", seed=seed, steps=steps)
    res = tk.train(cfg, background=provider("procedural", root), data_dir=root / "data", out_dir=root / "calib",
                   splits=splits_for("procedural", root))
    print("RESULT " + json.dumps({"train_s": res["train_s"], "steps": steps,
                                  "max_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}), flush=True)


def calibrate(root: Path, k: int, steps: int, gpu: int, out: Path) -> dict:
    """k concurrent short runs on one GPU: aggregate steps/s and the peak GPU memory (nvidia-smi, every 1 s)."""
    import subprocess

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    t0 = time.time()
    logs = [out.parent / f"{out.stem}_{i}.log" for i in range(k)]  # files, not pipes: a full pipe blocks a child
    procs = [subprocess.Popen([sys.executable, "-m", "integrations.drone_mujoco.splat.perception_exp", "calib_one",
                               "--root", str(root), "--name", f"calib_k{k}_{i}", "--steps", str(steps),
                               "--seed", str(i)], env=env, stdout=open(logs[i], "w"), stderr=subprocess.STDOUT)
             for i in range(k)]
    peak = 0.0
    total = None
    while any(p.poll() is None for p in procs):
        q = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(",")
        if len(q) == 2:
            peak, total = max(peak, float(q[0]) / 1024), float(q[1]) / 1024
        time.sleep(1.0)
    runs = []
    for log in logs:
        line = [x for x in log.read_text().splitlines() if x.startswith("RESULT ")]
        if line:
            runs.append(json.loads(line[0][7:]))
    row = {"processes": k, "steps_each": steps, "finished": len(runs), "wall_s": time.time() - t0,
           "train_s_max": max((r["train_s"] for r in runs), default=None),
           "steps_per_s_total": (sum(r["steps"] for r in runs) / max(r["train_s"] for r in runs)) if runs else None,
           "gpu_mem_peak_gb": peak, "gpu_mem_total_gb": total}
    out.write_text(json.dumps(row, indent=1))
    print("CALIB " + json.dumps(row), flush=True)
    return row


def choose_processes(files: list, mem_cap: float = 0.8, gain: float = 1.05) -> int:
    """Processes per GPU: raise k while the total steps/s still rises by 5 % and memory stays below 80 %."""
    rows = sorted((json.loads(Path(f).read_text()) for f in files), key=lambda r: r["processes"])
    rows = [r for r in rows if r["steps_per_s_total"] and r["finished"] == r["processes"]
            and r["gpu_mem_peak_gb"] <= mem_cap * r["gpu_mem_total_gb"]]
    best = rows[0] if rows else {"processes": 1, "steps_per_s_total": 0.0}
    for r in rows[1:]:
        if r["steps_per_s_total"] >= gain * best["steps_per_s_total"]:
            best = r
    return int(best["processes"])


def t_interval(x: np.ndarray) -> list:
    """95 % Student-t interval of the mean over seeds."""
    t975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262,
            11: 2.228, 12: 2.201}.get(len(x), 1.96)
    h = t975 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return [float(x.mean() - h), float(x.mean() + h)]


def summary(root: Path, out: Path) -> None:
    runs = [json.loads(p.read_text()) for p in sorted((root / "runs").glob("*.json"))]
    table = {}
    for cond in CONDITIONS:
        rs = [r for r in runs if r.get("condition") == cond]
        if not rs:
            continue
        table[cond] = {"seeds": [r["config"]["seed"] for r in rs], "train_s": [r["train_s"] for r in rs],
                       "gpu": rs[0]["gpu"]}
        for t in EXTRA_TESTS:
            per = {m: np.array([r["splat_tests"][t][m] for r in rs]) for m in METRICS}
            table[cond][t] = {m: {"mean": float(v.mean()), "ci95_seeds": t_interval(v), "per_seed": v.tolist()}
                              for m, v in per.items()}
            table[cond][t]["corner_err_ci95_images_per_seed"] = [r["splat_tests"][t]["corner_err_px_mean_ci95"]
                                                                 for r in rs]
            table[cond][t]["pose_ok_ci95_wilson_per_seed"] = [r["splat_tests"][t]["pose_ok_ci95"] for r in rs]
            table[cond][t]["n"] = rs[0]["splat_tests"][t]["n"]
        table[cond]["lesson_tests_best_val"] = {
            s: float(np.mean([r["test"]["best_val"][s]["corner_err_px_mean"] for r in rs]))
            for s in ("test_iid", "shift_colour", "shift_light")}
    payload = {"what": "gate-corner network (perception/train_keypoints.train, default Config) under four "
                       "backgrounds; tests on a real scene never seen in training (room)",
               "pose_ok": "rotation error < 5 deg and translation error < 10 % (IPPE PnP on the 4 corners)",
               "intervals": "ci95_seeds: Student t over the seeds; per seed: bootstrap (corner error) and "
                            "Wilson (pose_ok) over the test images",
               "table": table}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print(f"{'condition':14s} " + " ".join(f"{t:>24s}" for t in EXTRA_TESTS))
    for cond, row in table.items():
        cells = []
        for t in EXTRA_TESTS:
            e, o = row[t]["corner_err_px_mean"], row[t]["pose_ok_rate"]
            cells.append(f"{e['mean']:6.2f}+-{(e['ci95_seeds'][1] - e['mean']):5.2f}px ok {o['mean']:.2f}")
        print(f"{cond:14s} " + " ".join(f"{c:>24s}" for c in cells))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["data", "worker", "summary", "calib_one", "calibrate", "choose"])
    ap.add_argument("--name", default="calib")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=1, help="calibrate: concurrent runs on the GPU")
    ap.add_argument("--gpu", type=int, default=0, help="calibrate: GPU index")
    ap.add_argument("--files", nargs="*", type=Path, default=[], help="choose: calibration files")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--steps", type=int, default=None, help="override the steps (smoke test)")
    ap.add_argument("--parts", nargs="+", default=list(DATA_PARTS), choices=DATA_PARTS, help="data: which parts")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cmd == "data":
        build_data(a.root, a.workers, a.parts)
    elif a.cmd == "worker":
        worker(a.root, a.shard, a.nshards, a.steps)
    elif a.cmd == "calib_one":
        calib_one(a.root, a.name, a.steps or 300, a.seed)
    elif a.cmd == "calibrate":
        calibrate(a.root, a.k, a.steps or 300, a.gpu, a.out)
    elif a.cmd == "choose":
        print(choose_processes(a.files))
    else:
        summary(a.root, a.out)


if __name__ == "__main__":
    main()
