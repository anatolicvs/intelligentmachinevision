"""Stages "train" and "eval": a lift policy for the OpenArm in the exported scene, learned with PPO of DexRL.

The code is in real2sim2real/rl. The environment "dexrl" calls DexRL (NVIDIA License, research or evaluation only) at
run time. Both plugins read the selected robot stage. The training runs `n_seeds` seeds (default 1), one on each visible GPU at a time.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from ..core.bundle import SceneBundle


def gpus() -> list[str]:
    seen = os.environ.get("CUDA_VISIBLE_DEVICES")
    if seen is not None:
        return [x for x in seen.split(",") if x]
    listed = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, check=True)
    return listed.stdout.split()


def train(scene: Path, out: Path, params: dict) -> dict:
    """One run per seed: <out>/seed<k> with the checkpoint, its configuration and TensorBoard events."""
    out = Path(out)
    robot = SceneBundle(scene).stage_dir("robot")
    devices, seeds = gpus(), list(range(int(params.get("n_seeds", 1))))
    if not devices:
        raise RuntimeError("train.dexrl_lift needs a GPU")
    words = [f"algo_cfg.num_updates={int(params.get('updates', 1000))}", *params.get("recipe", [])]
    failed = []
    for first in range(0, len(seeds), len(devices)):          # one process on each GPU at a time
        jobs = []
        for device, seed in zip(devices, seeds[first:first + len(devices)]):
            run = out / f"seed{seed}"
            run.mkdir(parents=True, exist_ok=True)
            log = open(run / "train.log", "w")
            jobs.append((seed, subprocess.Popen(
                [sys.executable, "-W", "ignore", "-m", "real2sim2real.rl.train", "--robot-dir", str(robot), "--run-dir", str(run),
                 "--seed", str(seed), "--num-envs", str(int(params.get("num_envs", 8192))), *words], stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": device, "WANDB_MODE": "disabled"})))
        failed += [seed for seed, job in jobs if job.wait() != 0]
    if failed:
        raise RuntimeError(f"training failed for the seeds {failed}; see seed<k>/train.log in {out}")
    runs = [json.loads((out / f"seed{s}" / "policy.json").read_text()) for s in seeds]
    return {"runs": [f"seed{s}" for s in seeds], "control_steps_per_run": runs[0]["control_steps"],
            "curriculum_level": [r["curriculum"]["level"] for r in runs], "train_s": [r["train_s"] for r in runs]}


def evaluate(scene: Path, out: Path, params: dict) -> dict:
    """The trained policies against the scripted pick in MuJoCo C (real2sim2real/rl/evaluate.py)."""
    from ..rl import evaluate as E
    bundle, out = SceneBundle(scene), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted(p.parent for p in bundle.stage_dir("train").glob("seed*/COMPLETE"))
    argv = ["--robot-dir", str(bundle.stage_dir("robot")), "--runs", *map(str, runs), "--episodes", str(int(params.get("episodes", 100))),
            "--jitter", str(float(params.get("jitter_m", 0.03))), "--out", str(out / "lift_eval.json")]
    if params.get("workers"):
        argv += ["--workers", str(int(params["workers"]))]
    E.main(argv)
    table = json.loads((out / "lift_eval.json").read_text())["table"]
    return {"successes": {f"{t['who']}, friction {t['finger_friction']}": f"{t['successes']} of {t['episodes']}" for t in table}}
