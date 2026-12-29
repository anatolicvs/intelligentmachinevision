"""The deploy protocol of vla/nemotron_vla/so101_sim.py in one process (ours), for an environment that holds
both the simulator and the policy, such as the Kaggle notebook.

    python -m vla.rl_post_training.evaluate --checkpoint policy.pt --out DIR [--episodes 20] [--sets train paraphrase]

The cluster pipeline uses the two-process original (serve.py and `so101_sim.py deploy`). This file runs the same
steps without the TCP hop: the same Scene, the same episode plan (data.episode_plan, seed 10000 + i), the same
300 steps, the same policy (policy.VLAPolicy: RADIO online, the upstream sampler model.act, the CUDA or CPU
generator seeded by reset), the same summary with Wilson intervals. On another GPU or CPU type the numbers can
differ in the last bits, and a closed loop can turn such a difference into another episode.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=None, help="for each goal and set; default 20 as the protocol")
    p.add_argument("--sets", nargs="+", default=["train", "paraphrase"])
    p.add_argument("--device", default=None)
    args = p.parse_args()

    from vla.nemotron_vla import data, pins, so101_sim  # so101_sim first: it sets the CPU flags before torch
    import torch

    from vla.nemotron_vla.policy import VLAPolicy

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pol = VLAPolicy(args.checkpoint, device)
    scene = so101_sim.Scene()
    steps = scene.steps(pins.SO101_EVAL_SECONDS)
    per_goal = args.episodes or pins.SO101_EVAL_EPISODES
    sets = {"train": pins.SO101_INSTRUCTIONS, "paraphrase": pins.SO101_PARAPHRASES}
    result = {"policy": pol.info(), "device": device, "instruction_sets": {}}
    start = time.time()

    def act(obs, imgs):
        return pol.act(imgs, obs["policy"][0].numpy().astype(np.float32))

    for set_name in args.sets:
        texts = sets[set_name]
        records = []
        for i, goal, seed in data.episode_plan(pins.SO101_EVAL_SEED, per_goal, list(pins.SO101_GOALS)):
            pol.reset(texts[goal], seed)
            r = so101_sim.run_episode(scene, act, goal, seed, steps, record=False, cams=True)["outcome"]
            r["instruction"] = texts[goal]
            records.append(r)
            print(f"[evaluate] {set_name:10s} {i:3d} {goal:5s} seed {seed} success {r['success']} "
                  f"dist {r['dist'][goal]:.3f} nearest {r['nearest']} {r['seconds']:.1f}s", flush=True)
        result["instruction_sets"][set_name] = {"summary": so101_sim.summarize(records), "episodes": records}
    result["seconds"] = round(time.time() - start, 1)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "deploy.json").write_text(json.dumps(result, indent=1) + "\n")
    for set_name, block in result["instruction_sets"].items():
        s = block["summary"]["all"]
        print(f"[evaluate] {set_name}: success {s['success']}/{s['episodes']} wilson95 "
              f"[{s['wilson95'][0]:.2f}, {s['wilson95'][1]:.2f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
