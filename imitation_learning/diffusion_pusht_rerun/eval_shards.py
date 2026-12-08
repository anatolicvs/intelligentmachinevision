"""Run the final evaluation as shards on all GPUs of a node, then merge each policy into one eval_info.json (ours).

    python eval_shards.py --run RUN --policy NAME=FOLDER [--policy NAME=FOLDER ...] --gpus 0,1,2,3 --per-gpu 6 [--smoke]

Each shard is one process of the fork's eval.py through run_upstream.py (pins.eval_shards: 50 episodes with the
seeds START to START + 49, one batch of 50 environments). The script keeps at most PER_GPU processes on each GPU
(CUDA_VISIBLE_DEVICES), puts each new shard on the GPU with the fewest processes, and starts the next shard when
one ends. Outputs for each policy NAME:
    RUN/eval_NAME/shard_START/eval_info.json, videos/   the output of eval.py for one shard
    RUN/eval_NAME/shard_START.rrd, shard_START.out      the Rerun recording and the log of the shard
    RUN/eval_NAME/eval_info.json                         all episodes in seed order, aggregated again
    RUN/eval_NAME/videos                                 a link to the videos of the first shard
The exit status is 1 when a shard fails or when the merged seeds are not START_0 to START_0 + EPISODES - 1.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pins  # noqa: E402


def merge(infos: list[dict], walls: list[float] | None = None) -> dict:
    """One eval_info.json from the eval_info.json of the shards: episodes in seed order, means of all episodes."""
    episodes = sorted((e for info in infos for e in info["per_episode"]), key=lambda e: e["seed"])
    seeds = [e["seed"] for e in episodes]
    if seeds != list(range(seeds[0], seeds[0] + len(seeds))):
        raise ValueError("the shards do not give each seed once, without a gap")
    n = len(episodes)
    aggregated = {"avg_sum_reward": sum(e["sum_reward"] for e in episodes) / n,
                  "avg_max_reward": sum(e["max_reward"] for e in episodes) / n,
                  "pc_success": 100 * sum(bool(e["success"]) for e in episodes) / n,
                  "eval_s": max(walls) if walls else max(info["aggregated"]["eval_s"] for info in infos),
                  "eval_s_sum_of_shards": sum(info["aggregated"]["eval_s"] for info in infos)}
    for i, episode in enumerate(episodes):
        episode["episode_ix"] = i
    return {"per_episode": episodes, "aggregated": aggregated, "shards": len(infos),
            "video_paths": infos[0].get("video_paths", [])}


def shard_command(python: str, run: Path, name: str, folder: str, start: int, n: int, batch: int) -> list[str]:
    out = run / f"eval_{name}"
    return [python, str(HERE / "run_upstream.py"), "eval", "--rrd", str(out / f"shard_{start}.rrd"), "--deterministic",
            "--", "-p", folder, "--out-dir", str(out / f"shard_{start}"), f"eval.n_episodes={n}",
            f"eval.batch_size={batch}", f"seed={start}", "device=cuda"]


def run_pool(tasks: list[tuple[str, list[str], Path]], gpus: list[str], per_gpu: int) -> dict[str, tuple[int, float]]:
    """Run (key, command, log) tasks with at most per_gpu processes on each GPU. Returns key -> (exit code, seconds)."""
    waiting, running, done = list(tasks), {}, {}
    load = {gpu: 0 for gpu in gpus}
    while waiting or running:
        while waiting and min(load.values()) < per_gpu:
            gpu = min(gpus, key=lambda g: load[g])  # the GPU with the fewest processes: shards spread evenly
            key, command, log = waiting.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            handle = open(log, "w")
            running[key] = (subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT),
                            gpu, time.time(), handle)
            load[gpu] += 1
        time.sleep(2)
        for key in list(running):
            process, gpu, start, handle = running[key]
            if process.poll() is not None:
                handle.close()
                done[key] = (process.returncode, time.time() - start)
                load[gpu] -= 1
                del running[key]
                print(f"[eval_shards] {key} on GPU {gpu}: exit {process.returncode} after {done[key][1]:.0f} s",
                      flush=True)
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--policy", action="append", required=True, help="NAME=FOLDER of a pretrained_model")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--per-gpu", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    policies = dict(item.split("=", 1) for item in args.policy)
    shards = pins.eval_shards(args.smoke)
    tasks = []
    for name, folder in policies.items():
        out = args.run / f"eval_{name}"
        out.mkdir(parents=True, exist_ok=True)
        for start, n, batch in shards:
            command = shard_command(args.python, args.run, name, folder, start, n, batch)
            tasks.append((f"{name}/{start}", command, out / f"shard_{start}.out"))
    done = run_pool(tasks, args.gpus.split(","), args.per_gpu)
    status = 0
    for name in policies:
        out = args.run / f"eval_{name}"
        codes = [done[f"{name}/{start}"][0] for start, _, _ in shards]
        if any(codes):
            print(f"[eval_shards] {name}: {sum(1 for c in codes if c)} shards failed", flush=True)
            status = 1
            continue
        infos = [json.loads((out / f"shard_{start}" / "eval_info.json").read_text()) for start, _, _ in shards]
        try:
            merged = merge(infos, [done[f"{name}/{start}"][1] for start, _, _ in shards])
        except ValueError as error:
            print(f"[eval_shards] {name}: {error}", flush=True)
            status = 1
            continue
        (out / "eval_info.json").write_text(json.dumps(merged, indent=1) + "\n")
        videos = out / "videos"
        if not videos.exists():
            videos.symlink_to(f"shard_{shards[0][0]}/videos")
        agg = merged["aggregated"]
        print(f"[eval_shards] {name}: {len(merged['per_episode'])} episodes in {len(shards)} shards, "
              f"success {agg['pc_success']:.1f} %, avg max reward {agg['avg_max_reward']:.4f}, "
              f"wall {agg['eval_s']:.0f} s", flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
