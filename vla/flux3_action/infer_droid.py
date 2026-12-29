"""FLUX 3 Action on recorded DROID windows: action error, chunk latency and GPU memory.

    python -m vla.flux3_action.infer_droid prepare --out RUN/obs.npz --per-episode 4
    python -m vla.flux3_action.infer_droid run --obs RUN/obs.npz --variant root --out RUN/root.json \
        [--loader native] [--steps 4] [--guidance 4] [--guidance-action 1] [--timed 20]
    python -m vla.flux3_action.infer_droid report --run RUN --out results/droid.json

`run` predicts one 32-step chunk for each window and compares it with the 32 recorded commands.
The error of a hold baseline (the current state repeated) sets the scale. The first `--timed` windows
are timed with CUDA synchronization after `--warmup` untimed calls; run timed workers alone on a GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from vla.flux3_action import pins


def prepare(out: Path, per_episode: int) -> None:
    from vla.flux3_action import droid_data as dd

    rows = []
    for ep in dd.episodes():
        rows += dd.observations(ep, dd.spaced_starts(ep, per_episode))
    np.savez_compressed(
        out,
        episode=np.array([r["episode"] for r in rows]), start=np.array([r["start"] for r in rows]),
        task=np.array([r["task"] for r in rows]), state=np.stack([r["state"] for r in rows]),
        target=np.stack([r["target"] for r in rows]),
        **{f"img_{i}": np.stack([r["images"][k] for r in rows]) for i, k in enumerate(pins.CAMERA_KEYS)})
    print(f"[prepare] {len(rows)} windows from {len(set(r['episode'] for r in rows))} episodes -> {out}")


def load_obs(path: Path) -> list[dict]:
    z = np.load(path)
    return [{"images": {k: z[f"img_{i}"][j] for i, k in enumerate(pins.CAMERA_KEYS)}, "state": z["state"][j],
             "task": str(z["task"][j]), "target": z["target"][j], "episode": int(z["episode"][j]),
             "start": int(z["start"][j])} for j in range(len(z["state"]))]


def errors(pred: np.ndarray, target: np.ndarray, state: np.ndarray) -> dict:
    """Mean absolute error over the chunk: arm joints (rad), gripper (fraction), per horizon step."""
    hold = np.broadcast_to(state, target.shape)
    return {
        "arm_mae": float(np.abs(pred[:, :7] - target[:, :7]).mean()),
        "gripper_mae": float(np.abs(pred[:, 7] - target[:, 7]).mean()),
        "hold_arm_mae": float(np.abs(hold[:, :7] - target[:, :7]).mean()),
        "hold_gripper_mae": float(np.abs(hold[:, 7] - target[:, 7]).mean()),
        "arm_mae_by_step": np.abs(pred[:, :7] - target[:, :7]).mean(axis=1).tolist(),
        "hold_arm_mae_by_step": np.abs(hold[:, :7] - target[:, :7]).mean(axis=1).tolist(),
        "first_step_arm_mae": float(np.abs(pred[0, :7] - target[0, :7]).mean()),
    }


def run(args) -> None:
    import torch

    from vla.flux3_action import runner

    obs = load_obs(args.obs)
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        obs = obs[i::n]
    t0 = time.perf_counter()
    policy = runner.load(args.variant, loader=args.loader, device="cuda",
                         offload_text_encoder=args.offload_text_encoder, compile_dit=args.compile_dit)
    load_s = time.perf_counter() - t0
    policy.set_sampler(args.steps, args.guidance, args.guidance_action, args.seed)
    mem_load = torch.cuda.memory_allocated() / 2**30
    for o in obs[: args.warmup]:
        policy.predict(o)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows, times, preds = [], [], []
    batch_out = {}
    if args.batch > 1:
        # latency of one robot: single calls on the first windows; then all windows in batches for throughput
        for o in obs[: args.timed]:
            torch.cuda.synchronize()
            t = time.perf_counter()
            policy.predict(o)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        batch_out["peak_memory_single_gib"] = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.reset_peak_memory_stats()
        t_all = time.perf_counter()
        for g in range(0, len(obs), args.batch):
            group = obs[g:g + args.batch]
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = policy.predict_batch(group)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
            for o, pred in zip(group, out):
                preds.append(pred)
                rows.append({"episode": o["episode"], "start": o["start"], "seconds": dt / len(group),
                             **errors(pred, o["target"], o["state"])})
        batch_out.update(batch=args.batch, windows_per_s=len(obs) / (time.perf_counter() - t_all))
    else:
        t_all = time.perf_counter()
        for j, o in enumerate(obs):
            torch.cuda.synchronize()
            t = time.perf_counter()
            pred = policy.predict(o)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
            if j < args.timed:
                times.append(dt)
            preds.append(pred)
            rows.append({"episode": o["episode"], "start": o["start"], "seconds": dt,
                         **errors(pred, o["target"], o["state"])})
        batch_out.update(batch=1, windows_per_s=len(obs) / (time.perf_counter() - t_all))
    out = {
        "variant": args.variant, "loader": policy.loader,
        "offload_text_encoder": args.offload_text_encoder, "sampler": policy.sampler(), "shard": args.shard,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "load_seconds": load_s,
        "memory_after_load_gib": mem_load, "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "latency_s": {"n": len(times), "p50": float(np.percentile(times, 50)) if times else None,
                      "p95": float(np.percentile(times, 95)) if times else None,
                      "mean": float(np.mean(times)) if times else None},
        "n_windows": len(rows), "windows": rows, "info": policy.info, **batch_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    np.save(args.out.with_suffix(".npy"), np.stack(preds))
    arm = np.mean([r["arm_mae"] for r in rows])
    print(f"[run] {args.variant}/{policy.loader} {policy.sampler()} windows {len(rows)} arm MAE {arm:.4f} rad "
          f"p50 {out['latency_s']['p50']} s peak {out['peak_memory_gib']:.1f} GiB -> {args.out}")


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def report(run_dir: Path, out: Path) -> None:
    table = []
    for p in sorted(run_dir.glob("*.json")):
        r = json.loads(p.read_text())
        if "windows" not in r:
            continue
        w = r["windows"]
        arm = np.array([x["arm_mae"] for x in w])
        table.append({
            "name": p.stem, "variant": r["variant"], "loader": r["loader"], "sampler": r["sampler"],
            "n_windows": len(w), "arm_mae": float(arm.mean()), "arm_mae_ci95": bootstrap_ci(arm),
            "gripper_mae": float(np.mean([x["gripper_mae"] for x in w])),
            "hold_arm_mae": float(np.mean([x["hold_arm_mae"] for x in w])),
            "arm_mae_by_step": np.mean([x["arm_mae_by_step"] for x in w], axis=0).tolist(),
            "hold_arm_mae_by_step": np.mean([x["hold_arm_mae_by_step"] for x in w], axis=0).tolist()
            if "hold_arm_mae_by_step" in w[0] else None,
            "latency_s": r["latency_s"], "peak_memory_gib": r["peak_memory_gib"],
            "memory_after_load_gib": r["memory_after_load_gib"], "gpu": r["gpu"], "torch": r.get("torch"),
            "compile_dit": bool(r.get("info", {}).get("compile_dit")), "load_seconds": r.get("load_seconds"),
            "batch": r.get("batch", 1), "windows_per_s": r.get("windows_per_s"),
            "peak_memory_single_gib": r.get("peak_memory_single_gib"),
        })
    # a batched run against the single-window run of the same package and sampler: same noise, same chunks?
    single = {(e["variant"], e["loader"], json.dumps(e["sampler"], sort_keys=True)): e["name"]
              for e in table if e["batch"] == 1}
    for e in table:
        ref = single.get((e["variant"], e["loader"], json.dumps(e["sampler"], sort_keys=True)))
        if e["batch"] > 1 and ref:
            a, b = np.load(run_dir / f"{e['name']}.npy"), np.load(run_dir / f"{ref}.npy")
            if a.shape == b.shape:
                e["vs_single"] = {"run": ref, "max_abs_rad": float(np.abs(a - b)[..., :7].max()),
                                  "mean_abs_rad": float(np.abs(a - b)[..., :7].mean())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"slurm_job": os.environ.get("SLURM_JOB_ID"), "runs": table}, indent=1))
    for t in table:
        print(f"{t['name']:24s} arm {t['arm_mae']:.4f} [{t['arm_mae_ci95'][0]:.4f}, {t['arm_mae_ci95'][1]:.4f}] "
              f"hold {t['hold_arm_mae']:.4f} grip {t['gripper_mae']:.3f} p50 {t['latency_s']['p50']} "
              f"peak {t['peak_memory_gib']:.1f} GiB")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-episode", type=int, default=4)
    r = sub.add_parser("run")
    r.add_argument("--obs", type=Path, required=True)
    r.add_argument("--variant", default="root", choices=list(pins.VARIANTS))
    r.add_argument("--loader", choices=["lerobot", "native"], default=None)
    r.add_argument("--steps", type=int)
    r.add_argument("--guidance", type=float)
    r.add_argument("--guidance-action", type=float)
    r.add_argument("--seed", type=int)
    r.add_argument("--timed", type=int, default=0, help="time the first N windows")
    r.add_argument("--batch", type=int, default=1,
                   help="windows per call after the timed single calls (LeRobot loader)")
    r.add_argument("--warmup", type=int, default=2)
    r.add_argument("--shard", default="", help="i/n: every n-th window from i")
    r.add_argument("--offload-text-encoder", action="store_true", help="flux-action loader only")
    r.add_argument("--compile-dit", action="store_true",
                   help="flux-action loader only: compile the DiT and the VAE encoder; raise --warmup to 3 or more")
    r.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("report")
    q.add_argument("--run", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        prepare(args.out, args.per_episode)
    elif args.cmd == "run":
        run(args)
    else:
        report(args.run, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
