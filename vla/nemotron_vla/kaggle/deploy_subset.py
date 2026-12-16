"""SO-101 closed-loop episodes against the VLA server, for the first part of the evaluation plan (ours).

Runs in the Playground environment, as `so101_sim.py deploy` does, with the same scene, plan, seeds and steps:

  python -m vla.nemotron_vla.kaggle.deploy_subset --port-file FILE --out DIR --train 5 --paraphrase 1

--train N runs the first N episodes for each goal with the training instructions: seeds 10000 to 10000 + 2N - 1,
the goals alternate (left, right, left, ...). --paraphrase M then runs the first M episodes for each goal with the
paraphrases. `so101_sim.py deploy` runs the same two sets in the same order with N = M = 20.

DIR/deploy.json has the form of the deploy.json of `so101_sim.py deploy`. Each episode record also holds its index
and the physics digest (SHA-256 of its observations and actions), so two runs can be compared bit for bit.
DIR/frames.npz holds the frames of both cameras for the first episode of each goal and each set.
DIR/cube_tracks.npz holds the cube centre (x, y, z in m) before each action of each episode, key <set>_<index>.
Reading the cube position changes nothing in the simulation.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

from vla.nemotron_vla import data, pins, so101_sim, wire  # so101_sim sets the CPU settings before torch loads


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--train", type=int, default=5, help="episodes for each goal, training instructions")
    parser.add_argument("--paraphrase", type=int, default=1, help="episodes for each goal, paraphrases")
    parser.add_argument("--wait", type=float, default=1800.0, help="seconds to wait for the server")
    args = parser.parse_args()

    port_file = pathlib.Path(args.port_file)
    deadline = time.time() + args.wait
    while not port_file.is_file():
        if time.time() > deadline:
            raise SystemExit(f"[deploy] no server: {port_file} did not appear in {args.wait} s")
        time.sleep(1.0)
    client = wire.Client(int(port_file.read_text().strip()))
    hello, _ = client.call({"op": "hello"})
    print(f"[deploy] server: {hello['name']}, cameras {hello['cameras']}", flush=True)
    start = time.time()
    scene = so101_sim.Scene()
    print(f"[deploy] scene built in {time.time() - start:.1f} s", flush=True)
    steps = scene.steps(pins.SO101_EVAL_SECONDS)
    goals = list(pins.SO101_GOALS)
    sets = {"train": (pins.SO101_INSTRUCTIONS, args.train), "paraphrase": (pins.SO101_PARAPHRASES, args.paraphrase)}

    track = []  # the cube centre before each action of the current episode

    def act(obs, imgs):
        track.append(scene.d.xpos[scene.cube].copy())
        o = obs["policy"][0].numpy().astype(np.float32)
        _, arrays = client.call({"op": "act"}, {"obs": o, **{f"images_{k}": v for k, v in imgs.items()}})
        return arrays["action"]

    result = {"policy": hello, "steps_per_episode": steps, "instruction_sets": {}}
    frames, tracks = {}, {}
    for set_name, (texts, per_goal) in sets.items():
        records = []
        for i, goal, seed in data.episode_plan(pins.SO101_EVAL_SEED, per_goal, goals):
            client.call({"op": "reset", "instruction": texts[goal], "seed": seed})
            track.clear()
            ep = so101_sim.run_episode(scene, act, goal, seed, steps, record=True, cams=True)
            tracks[f"{set_name}_{i}"] = np.asarray(track, dtype=np.float32)
            r, arrays = ep["outcome"], ep["arrays"]
            r.update(episode=i, instruction=texts[goal],
                     physics_digest=data.digest({"obs": arrays["obs"], "actions": arrays["actions"]}))
            if i < len(goals):
                for cam in pins.SO101_CAMERAS:
                    key = so101_sim.cam_key(cam)
                    frames[f"{set_name}_{goal}_{key}"] = arrays[f"images_{key}"]
            records.append(r)
            print(f"[deploy] {set_name:10s} {i:3d} {goal:5s} seed {seed} success {r['success']} "
                  f"dist {r['dist'][goal]:.3f} nearest {r['nearest']} {r['seconds']:.1f}s", flush=True)
        if records:
            result["instruction_sets"][set_name] = {"summary": so101_sim.summarize(records), "episodes": records}
    client.close()
    result["seconds"] = round(time.time() - start, 1)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "deploy.json").write_text(json.dumps(result, indent=1) + "\n")
    np.savez_compressed(out / "frames.npz", **frames)
    np.savez_compressed(out / "cube_tracks.npz", **tracks)
    for set_name, block in result["instruction_sets"].items():
        s = block["summary"]["all"]
        print(f"[deploy] {set_name}: success {s['success']}/{s['episodes']}")
    print(f"[deploy] {result['seconds']} s -> {out / 'deploy.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
