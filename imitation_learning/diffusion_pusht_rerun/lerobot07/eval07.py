"""Run lerobot-eval of LeRobot 0.7 as shards on all GPUs of a node, then merge each policy (ours).

    python eval07.py --run RUN --policy NAME=FOLDER [--policy NAME=FOLDER ...] --gpus 0,1,2,3 --per-gpu 8 \
        [--shard 100] [--smoke]

Each shard is one `lerobot-eval` process with --seed=START, 50 episodes (or --shard) and as many environments in
one batch (pins07.eval_shards). lerobot-eval gives environment i of the batch the seed START + i (lerobot_eval.py lines 583 to
585) and seeds PyTorch with START (line 833). pool07.run_pool keeps at most PER_GPU processes on each GPU.
Outputs for each policy NAME:
    RUN/eval_NAME/shard_START/eval_info.json, videos/   the output of lerobot-eval for one shard
    RUN/eval_NAME/shard_START.out                      the log of the shard
    RUN/eval_NAME/eval_info.json                        all episodes in seed order, with the seed of each episode
    RUN/eval_shards.json                                GPU, start, end and exit code of each shard
The eval_info.json of LeRobot 0.7 lists the episodes of a task in rollout order without their seeds
(lerobot_eval.py lines 999 to 1005). merge() gives episode i of a shard the seed START + i.
The exit status is 1 when a shard fails or when the merged seeds are not START_0 to START_0 + EPISODES - 1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pins07  # noqa: E402
from pool07 import run_pool  # noqa: E402


def shard_episodes(info: dict, start: int) -> list[dict]:
    """The episodes of one shard of lerobot-eval 0.7, each with its seed."""
    tasks = info["per_task"]
    if len(tasks) != 1:
        raise ValueError(f"PushT has one task, the shard has {len(tasks)}")
    metrics = tasks[0]["metrics"]
    n = len(metrics["successes"])
    if not len(metrics["max_rewards"]) == len(metrics["sum_rewards"]) == n == info["overall"]["n_episodes"]:
        raise ValueError("the lists of the shard differ in length")
    return [{"seed": start + i, "success": bool(metrics["successes"][i]),
             "max_reward": float(metrics["max_rewards"][i]), "sum_reward": float(metrics["sum_rewards"][i])}
            for i in range(n)]


def merge(shards: list[tuple[int, dict]], walls: list[float] | None = None) -> dict:
    """One result from (START, eval_info.json) of each shard: episodes in seed order and their means."""
    episodes = sorted((e for start, info in shards for e in shard_episodes(info, start)), key=lambda e: e["seed"])
    seeds = [e["seed"] for e in episodes]
    if seeds != list(range(seeds[0], seeds[0] + len(seeds))):
        raise ValueError("the shards do not give each seed once, without a gap")
    n = len(episodes)
    aggregated = {"avg_sum_reward": sum(e["sum_reward"] for e in episodes) / n,
                  "avg_max_reward": sum(e["max_reward"] for e in episodes) / n,
                  "pc_success": 100 * sum(e["success"] for e in episodes) / n,
                  "n_episodes": n,
                  "eval_s": max(walls) if walls else max(info["overall"]["eval_s"] for _, info in shards),
                  "eval_s_sum_of_shards": sum(info["overall"]["eval_s"] for _, info in shards)}
    for i, episode in enumerate(episodes):
        episode["episode_ix"] = i
    return {"per_episode": episodes, "aggregated": aggregated, "shards": len(shards)}


def shard_command(cli: str, run: Path, name: str, folder: str, start: int, n: int, batch: int) -> list[str]:
    out = run / f"eval_{name}" / f"shard_{start}"
    return [cli, *pins07.eval_args(folder, str(out), start, n, batch)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--policy", action="append", required=True, help="NAME=FOLDER of a pretrained_model")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--per-gpu", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--shard", type=int, default=None, help="episodes of a shard and environments in one batch")
    parser.add_argument("--cli", default=str(Path(sys.executable).parent / "lerobot-eval"))
    args = parser.parse_args(argv)
    policies = dict(item.split("=", 1) for item in args.policy)
    shards = pins07.eval_shards(args.smoke, args.shard)
    tasks = []
    for name, folder in policies.items():
        out = args.run / f"eval_{name}"
        out.mkdir(parents=True, exist_ok=True)
        for start, n, batch in shards:
            tasks.append((f"{name}/{start}", shard_command(args.cli, args.run, name, folder, start, n, batch),
                          out / f"shard_{start}.out"))
    done = run_pool(tasks, {gpu: args.per_gpu for gpu in args.gpus.split(",")})
    shard_file = args.run / "eval_shards.json"
    record = json.loads(shard_file.read_text()) if shard_file.exists() else {}
    record.update({key: {**done[key], "per_gpu": args.per_gpu, "episodes": n}
                   for key in done for start, n, _ in shards if key.endswith(f"/{start}")})
    shard_file.write_text(json.dumps(record, indent=1) + "\n")
    status = 0
    for name in policies:
        out = args.run / f"eval_{name}"
        codes = [done[f"{name}/{start}"]["exit"] for start, _, _ in shards]
        if any(codes):
            print(f"[eval07] {name}: {sum(1 for c in codes if c)} shards failed", flush=True)
            status = 1
            continue
        infos = [(start, json.loads((out / f"shard_{start}" / "eval_info.json").read_text()))
                 for start, _, _ in shards]
        try:
            merged = merge(infos, [done[f"{name}/{start}"]["seconds"] for start, _, _ in shards])
        except ValueError as error:
            print(f"[eval07] {name}: {error}", flush=True)
            status = 1
            continue
        (out / "eval_info.json").write_text(json.dumps(merged, indent=1) + "\n")
        agg = merged["aggregated"]
        print(f"[eval07] {name}: {agg['n_episodes']} episodes in {len(shards)} shards, "
              f"success {agg['pc_success']:.1f} %, avg max reward {agg['avg_max_reward']:.4f}, "
              f"wall {agg['eval_s']:.0f} s", flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
