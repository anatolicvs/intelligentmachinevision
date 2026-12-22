"""Throughput of the MJX training task on one GPU: environment steps per second for each back end and batch size.

  python -m real2sim2real.robots.g1_loco.bench --out bench.json --impl jax warp --num-envs 8192 16384
"""
from __future__ import annotations

import argparse
import json
import os
import time

import jax
import jax.numpy as jp

from . import env as E


def bench(impl: str, n: int, steps: int = 40) -> dict:
    over = {"impl": impl}
    if impl == "warp":
        over["naconmax"] = 16 * n
    env = E.G1LocoEnv(E.default_config(), over)
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    t = time.time()
    s = reset(jax.random.split(jax.random.PRNGKey(0), n))
    a = jp.zeros((n, env.action_size))
    s = step(s, a)
    jax.block_until_ready(s.obs)
    compile_s = time.time() - t
    t = time.time()
    for _ in range(steps):
        s = step(s, a)
    jax.block_until_ready(s.obs)
    dt = time.time() - t
    stats = jax.devices()[0].memory_stats() or {}
    # Sanity of the back end: share of standing robots whose foot contact sensors fire after one step.
    s0 = step(reset(jax.random.split(jax.random.PRNGKey(1), 256)), jp.zeros((256, env.action_size)))
    found = [float((s0.data.sensordata[:, env._sensor_adr[f"{k}_foot_floor_found"]] > 0).mean())
             for k in ("left", "right")]
    return {"impl": impl, "num_envs": n, "compile_s": round(compile_s, 1), "env_steps_per_s": round(steps * n / dt),
            "foot_contact_found_after_1_step": found,
            "peak_bytes_in_use": stats.get("peak_bytes_in_use"), "device": str(jax.devices()[0])}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--impl", nargs="+", default=["jax", "warp"])
    ap.add_argument("--num-envs", type=int, nargs="+", default=[8192])
    a = ap.parse_args(argv)
    res = []
    for impl in a.impl:
        for n in a.num_envs:
            try:
                r = bench(impl, n)
            except Exception as e:  # noqa: BLE001  (report a failing back end, go on with the next one)
                r = {"impl": impl, "num_envs": n, "error": repr(e)[:400]}
            print(json.dumps(r), flush=True)
            res.append(r)
    with open(a.out, "w") as f:
        json.dump({"slurm_job_id": os.environ.get("SLURM_JOB_ID"), "results": res}, f, indent=2)


if __name__ == "__main__":
    main()
