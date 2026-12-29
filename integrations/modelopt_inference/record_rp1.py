"""Record real observations of the RP1 walking policy in CPU MuJoCo.

This script runs in the RP1 environment (`integrations/rp1/install_env.sh`), not in
the ModelOpt environment. It drives the trained ONNX policy with the evaluation loop
of `integrations/rp1/eval_policy.py` and keeps each policy input and output.

  $IMV_DATA/rp1/venv/bin/python integrations/modelopt_inference/record_rp1.py --out FILE.npz

The file holds two sets with different seeds:
  calib_obs, calib_actions       for the calibration of the quantizers
  heldout_obs, heldout_actions   for the error of the optimized model
The actions come from the ONNX file that the upstream play script exported. They are
the reference for our own PyTorch module of the actor.
"""

import argparse
import json
import os
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "integrations" / "rp1"))

import rp1_common as rc  # noqa: E402
from eval_policy import episode_commands, run_episode  # noqa: E402
from policy_runner import OnnxPolicy, Rp1Simulation, Timing  # noqa: E402

RUN_NAME = os.environ.get("RP1_RUN_NAME", "2026-11-29_00-38-04")
DEFAULT_POLICY = rc.RP1_ROOT / "runs" / "logs" / "rsl_rl" / "rp1_24dof_flat" / RUN_NAME / "exported" / "policy.onnx"


class Recorder:
    """Wraps a policy and keeps each input and output."""

    def __init__(self, policy):
        self.policy, self.obs, self.actions = policy, [], []

    def __call__(self, obs):
        action = self.policy(obs)
        self.obs.append(np.array(obs, dtype=np.float32))
        self.actions.append(np.array(action, dtype=np.float32))
        return action


def record(policy_file, episodes, seconds, seed0):
    cfg = rc.load_deploy_config("rp1_24dof", "default")
    recorder = Recorder(OnnxPolicy(policy_file, cfg.obs_size, cfg.joint_num))
    sim = Rp1Simulation(rc.VARIANTS["24dof"], cfg, recorder, Timing.deploy(cfg))
    falls = 0
    for episode, command in enumerate(episode_commands(cfg, episodes, seed0)):
        falls += int(run_episode(sim, command, seed0 + episode, seconds)["fell"])
    return np.array(recorder.obs), np.array(recorder.actions), falls


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--policy", type=pathlib.Path, default=DEFAULT_POLICY)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()
    sets, meta = {}, {"model": "rp1_flat", "policy_file": args.policy.name, "episodes": args.episodes,
                      "seconds": args.seconds, "simulation": "plain CPU MuJoCo, deploy timing"}
    for name, seed0 in (("calib", 1000), ("heldout", 5000)):
        obs, actions, falls = record(args.policy, args.episodes, args.seconds, seed0)
        sets[f"{name}_obs"], sets[f"{name}_actions"] = obs, actions
        meta[name] = {"seed0": seed0, "samples": int(len(obs)), "falls": falls}
        print(f"[record_rp1] {name}: {len(obs)} samples, {falls} falls", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, meta=json.dumps(meta), **sets)
    print(f"[record_rp1] wrote {args.out}")


if __name__ == "__main__":
    main()
