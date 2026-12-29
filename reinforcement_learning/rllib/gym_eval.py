"""Evaluate a gymnasium checkpoint of the lesson without Ray (ours): the network and the observation filter of the
checkpoint, the deterministic action (the mean, `to_deterministic()`), fixed reset seeds.

  python -m reinforcement_learning.rllib.gym_eval RUN_DIR [RUN_DIR ...] --episodes 10
Writes RUN_DIR/eval_mean_action.json for each run: the return of each episode, the mean and the filter count.

Why: `Algorithm.evaluate()` of RLlib 2.61 gave lower and seed-dependent returns for our HalfCheetah runs than the
training episodes (README, section 13). This evaluation reads the same checkpoint that a deployment would read.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from .policy import SMALL_NUMBER, filter_stats, load_module

RESET_SEED = 1000            # episode i starts from env.reset(seed=RESET_SEED + i)


def make_actor(checkpoint: pathlib.Path):
    """obs (1-D numpy) -> deterministic action, as the env runner computes it (filter, forward_inference, dist)."""
    module = load_module(checkpoint)
    try:
        stats = filter_stats(checkpoint)
    except FileNotFoundError:
        stats = None                                   # SAC runs without a MeanStdFilter
    dist_cls = module.get_inference_action_dist_cls()

    def act(obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, np.float32)
        if stats is not None:
            x = np.clip((x - stats["mean"]) / (stats["std"] + SMALL_NUMBER), -stats["clip"], stats["clip"])
        with torch.no_grad():
            out = module.forward_inference({"obs": torch.as_tensor(x, dtype=torch.float32)[None]})
            a = dist_cls.from_logits(out["action_dist_inputs"]).to_deterministic().sample()
        return a[0].numpy()

    return act, (stats or {}).get("count")


def evaluate(run: pathlib.Path, episodes: int) -> dict:
    import gymnasium as gym
    cfg = json.loads((run / "config.json").read_text())
    env_id = cfg["args"]["env"]
    act, count = make_actor(run / "checkpoint")
    env = gym.make(env_id)
    low, high = env.action_space.low, env.action_space.high
    returns = []
    for i in range(episodes):
        obs, _ = env.reset(seed=RESET_SEED + i)
        total, done = 0.0, False
        while not done:
            a = np.clip(act(obs), -1.0, 1.0)                  # normalize_actions=True: [-1, 1] -> the action box
            obs, r, term, trunc, _ = env.step(low + (a + 1.0) * 0.5 * (high - low))
            total += float(r)
            done = term or trunc
        returns.append(total)
    out = {"env": env_id, "episodes": episodes, "reset_seed": RESET_SEED, "action": "deterministic (mean)",
           "returns": returns, "return_mean": float(np.mean(returns)), "filter_count": count}
    (run / "eval_mean_action.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--episodes", type=int, default=10)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    for r in args.runs:
        out = evaluate(pathlib.Path(r), args.episodes)
        print(f"[gym_eval] {pathlib.Path(r).name}: return {out['return_mean']:.1f} over {args.episodes} episodes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
