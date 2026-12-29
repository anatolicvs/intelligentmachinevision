"""Closed-loop evaluation in the SO-101 scene: one shard of the episode list, against one policy server (ours).

Runs in the Playground environment of vla/nemotron_vla, from the repository root, with MUJOCO_GL=egl:

    python -m vla.sagevla_a2.evaluate --port-file FILE --out shard_0.json --shard 0 --shards 4 \
        --reasoning none text

The protocol is that of vla/nemotron_vla, section 10 (read only, imported): 20 episodes for each goal and
each instruction set ("train", "paraphrase"), the episode plan data.episode_plan(pins.SO101_EVAL_SEED, 20,
goals), 300 control steps, success if the cube centre ends within 5 cm of the named goal. The job list is
(reasoning mode, instruction set, episode); shard k takes every job whose position modulo `shards` is k.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np


def jobs(reasoning: list[str], per_goal: int, sets: tuple[str, ...] = ("train", "paraphrase")) -> list[dict]:
    from vla.nemotron_vla import data, pins  # noqa: PLC0415

    texts_of = {"train": pins.SO101_INSTRUCTIONS, "paraphrase": pins.SO101_PARAPHRASES}
    out = []
    for mode in reasoning:
        for set_name in sets:
            texts = texts_of[set_name]
            for i, goal, seed in data.episode_plan(pins.SO101_EVAL_SEED, per_goal, list(pins.SO101_GOALS)):
                out.append({"reasoning": mode, "set": set_name, "episode": i, "goal": goal, "seed": seed,
                            "instruction": texts[goal]})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--reasoning", nargs="+", default=["none"])
    parser.add_argument("--per-goal", type=int, default=20)
    parser.add_argument("--sets", nargs="+", default=["train", "paraphrase"], choices=["train", "paraphrase"])
    parser.add_argument("--videos", type=int, default=2, help="record the side camera of this many first jobs")
    parser.add_argument("--wait", type=float, default=3600.0)
    args = parser.parse_args()

    from vla.nemotron_vla import pins, so101_sim, wire  # noqa: PLC0415

    port_file = pathlib.Path(args.port_file)
    deadline = time.time() + args.wait
    while not port_file.is_file():
        if time.time() > deadline:
            raise SystemExit(f"[eval] no server: {port_file} did not appear in {args.wait} s")
        time.sleep(1.0)
    client = wire.Client(int(port_file.read_text().strip()))
    hello, _ = client.call({"op": "hello"})
    scene = so101_sim.Scene()
    steps = scene.steps(pins.SO101_EVAL_SECONDS)
    mine = [j for k, j in enumerate(jobs(args.reasoning, args.per_goal, tuple(args.sets))) if k % args.shards == args.shard]
    print(f"[eval] shard {args.shard}/{args.shards}: {len(mine)} episodes, server {hello}", flush=True)

    def act(obs, imgs):
        o = obs["policy"][0].numpy().astype(np.float32)
        _, arrays = client.call({"op": "act"}, {"obs": o, **{f"images_{k}": v for k, v in imgs.items()}})
        return arrays["action"]

    records, videos = [], {}
    for n, job in enumerate(mine):
        client.call({"op": "reset", "instruction": job["instruction"], "seed": job["seed"],
                     "reasoning": job["reasoning"]})
        ep = so101_sim.run_episode(scene, act, job["goal"], job["seed"], steps, record=n < args.videos, cams=True)
        info, _ = client.call({"op": "episode"})
        r = dict(job, **ep["outcome"])
        r["chunk_seconds"] = info["chunk_seconds"]
        r["texts"] = info["texts"][:3] if job["reasoning"] != "none" else []
        r["texts_distinct"] = sorted({t["text"] for t in info["texts"]})[:8]
        records.append(r)
        if ep["arrays"]:
            videos[f"{job['reasoning']}_{job['set']}_{job['goal']}_{job['episode']}"] = ep["arrays"]["images_side"]
        print(f"[eval] {job['reasoning']:4s} {job['set']:10s} {job['episode']:3d} {job['goal']:5s} seed {job['seed']} "
              f"success {r['success']} dist {r['dist'][job['goal']]:.3f} nearest {r['nearest']} "
              f"chunk {1000 * np.mean(info['chunk_seconds']):.0f} ms {r['seconds']:.1f}s", flush=True)
    client.close()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"server": hello, "shard": args.shard, "shards": args.shards,
                               "episodes": records}, indent=1) + "\n")
    if videos:
        np.savez_compressed(out.with_suffix(".frames.npz"), **videos)
    print(f"[eval] shard {args.shard}: {sum(r['success'] for r in records)}/{len(records)} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
