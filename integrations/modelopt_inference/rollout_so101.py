"""Run the SO-101 vision policy in CPU MuJoCo: record observations, or measure the success rate.

This script runs in the MuJoCo Playground environment (see `slurms/playground_rl.sh`),
not in the ModelOpt environment. It builds the task as `shared/sim2sim_eval.py` does.

Record (the actor is the rsl_rl module with the training checkpoint):
  PY=third_party/mujoco_playground/.venv/bin/python
  $PY integrations/modelopt_inference/rollout_so101.py --record FILE.npz

Measure an exported ONNX policy (needs ONNX Runtime on PYTHONPATH):
  $PY integrations/modelopt_inference/rollout_so101.py --policy FILE.onnx --episodes 100 --out FILE.json

One flat observation is [state, 33 values | camera image 3 x 16 x 16, 768 values].
"""

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "shared"))

import sim2sim_eval  # noqa: E402

ENV = "SO101PickCubeVision"
DEFAULT_RUN = pathlib.Path(os.environ.get(
    "MODELOPT_SO101_VISION_RUN", pathlib.Path.home() / "rslrl_logs" / ENV / "seed0_25764967"))


def flat(obs):
    """rsl_rl observation groups -> one flat float32 row."""
    return torch.cat((obs["policy"].reshape(1, -1), obs["camera"].reshape(1, -1)), dim=1).float()


class OnnxActor:
    """An exported policy with one flat input, called like the rsl_rl actor."""

    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.name = self.session.get_inputs()[0].name

    def __call__(self, obs):
        return torch.from_numpy(self.session.run(None, {self.name: flat(obs).numpy()})[0])


def run(actor, wrapped, episodes, seed, record=None):
    """Runs `episodes` episodes. Returns one metrics dict for each episode."""
    torch.manual_seed(seed)
    obs, _ = wrapped.reset()
    results, steps = [], 0
    while len(results) < episodes:
        with torch.inference_mode():
            action = actor(obs)
        if record is not None:
            record["obs"].append(flat(obs).numpy()[0])
            record["actions"].append(action.numpy()[0].astype(np.float32))
        obs, _, dones, extras = wrapped.step(action)
        steps += 1
        if bool(dones.any()):
            metrics = {k.split("/", 1)[1]: float(v.float().mean())
                       for k, v in extras["log"].items() if k.startswith("Metrics/")}
            metrics["steps"] = steps
            results.append(metrics)
            steps = 0
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=pathlib.Path, default=DEFAULT_RUN, help="run directory or model_N.pt")
    parser.add_argument("--policy", type=pathlib.Path, default=None, help="ONNX file in place of the checkpoint")
    parser.add_argument("--record", type=pathlib.Path, default=None, help="write observations and actions (.npz)")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    wrapped, runner_cfg = sim2sim_eval.build(ENV, "cpp", "cpu")
    if args.policy is not None:
        actor, source = OnnxActor(args.policy), args.policy.name
    else:
        actor, checkpoint = sim2sim_eval.load_actor(wrapped, runner_cfg, args.run, "cpu")
        source = pathlib.Path(checkpoint).name

    if args.record is not None:
        sets, meta = {}, {"model": "so101_vision", "policy_file": source, "episodes": args.episodes,
                          "simulation": "plain CPU MuJoCo (impl cpp)"}
        for name, seed in (("calib", 100), ("heldout", 200)):
            record = {"obs": [], "actions": []}
            results = run(actor, wrapped, args.episodes, seed, record)
            sets[f"{name}_obs"], sets[f"{name}_actions"] = np.array(record["obs"]), np.array(record["actions"])
            rate = sum(r.get("success", 0.0) for r in results) / len(results)
            meta[name] = {"seed": seed, "samples": len(record["obs"]), "success_rate": rate}
            print(f"[rollout_so101] {name}: {len(record['obs'])} samples, success rate {rate:.2f}", flush=True)
        args.record.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.record, meta=json.dumps(meta), **sets)
        print(f"[rollout_so101] wrote {args.record}")
    else:
        start = time.time()
        results = run(actor, wrapped, args.episodes, args.seed)
        rate = sum(r.get("success", 0.0) for r in results) / len(results)
        summary = {"generated_by": "integrations/modelopt_inference/rollout_so101.py", "model": "so101_vision",
                   "host": os.environ.get("IMV_NODE_ALIAS", "not recorded"), "device": "cpu",
                   "env": ENV, "simulation": "plain CPU MuJoCo (impl cpp), 200 steps for each episode",
                   "policy": source, "episodes": len(results), "seed": args.seed,
                   "success_rate": rate, "successes": int(round(rate * len(results))),
                   "seconds": round(time.time() - start, 1), "per_episode": results}
        print(f"[rollout_so101] {source}: success rate {rate:.3f} over {len(results)} episodes")
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=1) + "\n")
    wrapped.close()


if __name__ == "__main__":
    main()
