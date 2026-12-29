"""Expert demonstrations of the SO-101 pick-cube task, collected in parallel over the CPU cores (ours).

Runs in the Playground environment of vla/nemotron_vla ($NVLA/playground_src/.venv), from the repository root,
with MUJOCO_GL=egl:

    python -m vla.sagevla_a2.collect --expert MODEL.pt --out DIR --per-goal 150 --workers 64

The scene, the PPO expert, the episode plan and the file format are those of vla/nemotron_vla (read only):
episode i has goal ("left", "right")[i % 2] and seed pins.SO101_COLLECT_SEED + i. `--first N` skips the
episodes before index N (the held-out episodes of the open-loop check). Episodes 0 to 99 of this
plan are the 100 demonstrations of the Nemotron-VLA lesson; `--compare DEMOS.json` checks their physics digests.
Each worker builds its own scene (same build seed, so the same robot) and renders with EGL on GPU
(worker index mod number of GPUs).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time

_STATE: dict = {}


def _init(expert: str, counter, n_gpus: int) -> None:
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    if n_gpus > 0:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index % n_gpus)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    from vla.nemotron_vla import so101_sim  # noqa: PLC0415  (torch and MuJoCo load in the worker)

    import torch  # noqa: PLC0415
    torch.set_num_threads(1)
    scene = so101_sim.Scene()
    actor, _ = so101_sim.load_expert(scene, pathlib.Path(expert))
    _STATE.update(scene=scene, act=so101_sim.expert_act(actor), sim=so101_sim)


def _episode(job: tuple[int, str, int, str]) -> dict:
    import numpy as np  # noqa: PLC0415

    from vla.nemotron_vla import data, pins  # noqa: PLC0415

    i, goal, seed, out = job
    sim, scene = _STATE["sim"], _STATE["scene"]
    path = pathlib.Path(out) / "episodes" / f"ep_{i:04d}.npz"
    ep = sim.run_episode(scene, _STATE["act"], goal, seed, scene.steps(pins.SO101_COLLECT_SECONDS), record=True, cams=True)
    r, arrays = ep["outcome"], ep["arrays"]
    n = len(arrays["obs"])
    arrays["instruction_id"] = np.full(n, list(pins.SO101_GOALS).index(goal), np.int32)
    arrays["step"] = np.arange(n, dtype=np.int32)
    r.update(episode=i,
             digest=data.save(path, arrays, {"episode": i, "goal": goal, "seed": seed, "outcome": dict(r)}),
             physics_digest=data.digest({"obs": arrays["obs"], "actions": arrays["actions"]}))
    return r


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--expert", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-goal", type=int, default=150)
    parser.add_argument("--first", type=int, default=0, help="skip the episodes before this index of the plan")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--gpus", type=int, default=0, help="spread EGL rendering over this many GPUs")
    parser.add_argument("--compare", default="", help="demos.json of vla/nemotron_vla: compare physics digests")
    args = parser.parse_args()

    from vla.nemotron_vla import data, pins  # numpy only

    out = pathlib.Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    plan = data.episode_plan(pins.SO101_COLLECT_SEED, args.per_goal, list(pins.SO101_GOALS))
    jobs = [(i, g, s, str(out)) for i, g, s in plan if i >= args.first]
    t = time.time()
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    with ctx.Pool(args.workers, initializer=_init, initargs=(args.expert, counter, args.gpus)) as pool:
        records = sorted(pool.map(_episode, jobs, chunksize=1), key=lambda r: r["episode"])
    seconds = time.time() - t
    meta = {
        "env": pins.SO101_ENV, "playground_commit": pins.PLAYGROUND_COMMIT, "expert": args.expert,
        "cameras": ["side", "wrist_cam"], "image": pins.SO101_IMAGE, "goals": pins.SO101_GOALS,
        "instructions": [pins.SO101_INSTRUCTIONS[g] for g in pins.SO101_GOALS],
        "obs_layout": {"joint_pos": [0, 6], "joint_vel": [6, 12], "gripper_to_cube": [12, 15],
                       "cube_to_goal": [15, 18], "last_action": [18, 24]},
        "seed": pins.SO101_COLLECT_SEED, "per_goal": args.per_goal, "first": args.first, "workers": args.workers,
        "seconds": round(seconds, 1), "episodes": records,
        "success": sum(r["success"] for r in records), "steps": sum(r["steps"] for r in records),
    }
    if args.compare:
        ref = {r["episode"]: r for r in json.loads(pathlib.Path(args.compare).read_text())["episodes"]}
        mine = {r["episode"]: r for r in records}
        same = [i for i in ref if i in mine and ref[i]["physics_digest"] == mine[i]["physics_digest"]]
        meta["compare"] = {"file": args.compare, "episodes": sum(i in mine for i in ref), "physics_equal": len(same),
                           "unequal": [i for i in ref if i in mine and i not in same][:10]}
    (out / "demos.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[collect] {len(records)} episodes, {meta['steps']} steps, expert success {meta['success']}/{len(records)}, "
          f"{seconds:.0f} s with {args.workers} workers -> {out}", flush=True)
    if "compare" in meta:
        print(f"[collect] physics digests equal to {args.compare}: {meta['compare']['physics_equal']}/"
              f"{meta['compare']['episodes']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
