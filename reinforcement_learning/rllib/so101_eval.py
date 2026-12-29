"""SO-101 word-goal evaluation on the deploy protocol of vla/nemotron_vla (ours).

The protocol is the one of `so101_sim.py expert` and `deploy`: the episode plan `data.episode_plan(pins.SO101_EVAL_SEED,
20, goals)` (20 episodes for each goal), `so101_sim.run_episode` for pins.SO101_EVAL_SECONDS (300 control steps),
success if the cube centre ends within pins.SO101_SUCCESS_RADIUS (0.05 m) of the named goal, Wilson 95 % intervals.
Episodes run in parallel processes; each episode starts from its own seed, so the order does not matter.

  python -m reinforcement_learning.rllib.so101_eval --checkpoint CKPT --out DIR [--workers 40]   # RLlib policy
  python -m reinforcement_learning.rllib.so101_eval --onnx policy.onnx --out DIR                  # ONNX Runtime
  python -m reinforcement_learning.rllib.so101_eval --expert model_999.pt --out DIR               # rsl_rl expert
A held-out check after a choice among policies: new episodes, --eval-seed 20000 --episodes 50 --tag _fresh.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np

_STATE = {}


def _init_worker(kind: str, path: str):
    os.environ.setdefault("MKL_CBWR", "COMPATIBLE")
    os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")
    import torch
    torch.set_num_threads(1)
    from vla.nemotron_vla import so101_sim
    from . import so101_env
    scene = so101_env.build_scene()
    if kind == "expert":
        actor, _ = so101_sim.load_expert(scene, pathlib.Path(path))
        act = so101_sim.expert_act(actor)
    elif kind == "onnx":
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

        def act(obs, _imgs):
            x = so101_env.make_obs(obs["policy"][0].numpy(), scene.goal)[None]
            return sess.run(None, {"obs": x})[0][0]
    else:
        from .policy import load_deploy_policy
        policy = load_deploy_policy(path)

        def act(obs, _imgs):
            x = torch.as_tensor(so101_env.make_obs(obs["policy"][0].numpy(), scene.goal)[None])
            with torch.inference_mode():
                return policy(x)[0].numpy()
    _STATE.update(scene=scene, act=act, so101_sim=so101_sim)


def _episode(task):
    i, goal, seed = task
    sim, scene = _STATE["so101_sim"], _STATE["scene"]
    from vla.nemotron_vla import pins
    out = sim.run_episode(scene, _STATE["act"], goal, seed, scene.steps(pins.SO101_EVAL_SECONDS),
                          record=False, cams=False)["outcome"]
    out["episode"] = i
    return out


def evaluate(kind: str, path: str, episodes: int = 20, workers: int = 8, eval_seed: int | None = None) -> dict:
    from vla.nemotron_vla import data, pins, so101_sim
    eval_seed = pins.SO101_EVAL_SEED if eval_seed is None else eval_seed
    plan = list(data.episode_plan(eval_seed, episodes, list(pins.SO101_GOALS)))
    start = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(workers, len(plan)), initializer=_init_worker, initargs=(kind, path)) as pool:
        records = sorted(pool.map(_episode, plan, chunksize=1), key=lambda r: r["episode"])
    return {"policy": kind, "path": "/".join(pathlib.Path(path).parts[-2:]), "protocol": {
        "plan": "data.episode_plan(eval_seed, episodes, goals)", "eval_seed": eval_seed,
        "episodes_per_goal": episodes, "steps": int(round(pins.SO101_EVAL_SECONDS / 0.02)),
        "success_radius_m": pins.SO101_SUCCESS_RADIUS}, "workers": workers,
        "seconds": round(time.time() - start, 1), "summary": so101_sim.summarize(records), "episodes": records}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint")
    g.add_argument("--onnx")
    g.add_argument("--expert")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=20, help="for each goal")
    p.add_argument("--workers", type=int, default=min(40, os.cpu_count() or 1))
    p.add_argument("--eval-seed", type=int, default=None,
                   help="first seed of the episode plan; default pins.SO101_EVAL_SEED (10000), the deploy protocol")
    p.add_argument("--tag", default="", help="suffix of the output file: so101_eval_KIND{TAG}.json")
    args = p.parse_args()
    kind, path = next((k, v) for k, v in (("checkpoint", args.checkpoint), ("onnx", args.onnx),
                                          ("expert", args.expert)) if v)
    result = evaluate(kind, path, args.episodes, args.workers, args.eval_seed)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"so101_eval_{kind}{args.tag}.json").write_text(json.dumps(result, indent=1) + "\n")
    s = result["summary"]
    print(f"[so101_eval] {kind}: success {s['all']['success']}/{s['all']['episodes']} wilson95 "
          f"[{s['all']['wilson95'][0]:.3f}, {s['all']['wilson95'][1]:.3f}] left {s['left']['success']} right "
          f"{s['right']['success']} in {result['seconds']} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
