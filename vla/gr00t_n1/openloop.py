"""Open-loop evaluation of a GR00T N1 policy on recorded episodes: unnormalized MSE per action group.

The protocol is the one of upstream scripts/eval_policy.py and gr00t/utils/eval.py (see common.chunked_rollout).
One run evaluates a grid: episodes x denoising steps K x instruction modes, with `samples` noise samples for
each observation in one batched call. Each episode has one noise seed, so all K, modes and models see the same
noise. --shard splits the episodes over processes; --merge joins the shard files.

    python -m vla.gr00t_n1.openloop --dataset demo --steps 1 2 4 8 16 --samples 8 --out FILE
    python -m vla.gr00t_n1.openloop --dataset cansort_heldout --modes correct empty wrong --samples 8 --out FILE
    python -m vla.gr00t_n1.openloop --dataset cansort_heldout --model CHECKPOINT_DIR --shard 0 4 --out PART0
    python -m vla.gr00t_n1.openloop --out FILE --merge PART0 PART1 PART2 PART3

Instruction modes:
    correct  the recorded instruction
    empty    the empty string
    wrong    the instruction of another episode: demo data: the next episode (cyclic), each episode has another
             object; CanSort: the other colour ("blue" <-> "red")
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from vla.gr00t_n1 import common, pins


def dataset_path(name: str) -> Path:
    if name == "demo":
        return pins.demo_dir()
    if name.startswith("cansort_"):
        return pins.split_dir(name.removeprefix("cansort_"))
    return Path(name)


def recorded_instruction(dataset, traj_id: int) -> str:
    return dataset.get_step_data(traj_id, 0)[pins.LANGUAGE_KEY][0]


def wrong_instruction(dataset, traj_id: int, ids: list[int]) -> str:
    text = recorded_instruction(dataset, traj_id)
    if "blue" in text or "red" in text:
        swapped = text.replace("blue", "\0").replace("red", "blue").replace("\0", "red")
        assert swapped != text
        return swapped
    nxt = ids[(ids.index(traj_id) + 1) % len(ids)]
    other = recorded_instruction(dataset, nxt)
    assert other != text, (traj_id, nxt, text)
    return other


def use_statistics_of(policy, dataset_name: str) -> None:
    """Replace the normalization statistics of the policy with those of a data set, as post-training does
    (gr00t/experiment/runner.py:74-84 writes train_dataset.metadata; Gr00tPolicy._load_metadata applies it)."""
    meta = common.load_dataset(dataset_path(dataset_name), policy).metadata
    policy._modality_transform.set_metadata(meta)
    policy.metadata = meta


def run(dataset_name: str, model: str | None, steps: list[int], samples: int, modes: list[str],
        episodes: int | None, max_steps: int | None, out: str, tag: str, shard: tuple[int, int] = (0, 1),
        stats: str | None = None) -> dict:
    t_load = time.time()
    policy = common.load_policy(model_path=model, denoising_steps=steps[0])
    if stats:
        use_statistics_of(policy, stats)
    dataset = common.load_dataset(dataset_path(dataset_name), policy)
    all_ids = common.episode_ids(dataset)
    ids = all_ids[:episodes] if episodes is not None else all_ids
    ids = ids[shard[0]::shard[1]]
    instructions = {i: recorded_instruction(dataset, i) for i in ids}
    wrong = {i: wrong_instruction(dataset, i, all_ids) for i in ids} if "wrong" in modes else {}
    load_s = time.time() - t_load
    rows, traces, call_s = [], {}, []
    t0 = time.time()
    for i in ids:
        cache = {}                                   # decoded frames of episode i, reused for each K and mode
        for k in steps:
            policy.denoising_steps = k
            for mode in modes:
                text = {"correct": None, "empty": "", "wrong": wrong.get(i)}[mode]
                # The same noise for each K, mode and model: one seed per episode, `samples` rows per call.
                common.seed_all(pins.NOISE_SEED * 100003 + i)
                roll = common.chunked_rollout(policy, dataset, i, steps=max_steps, instruction=text,
                                              n_samples=samples, cache=cache)
                call_s += roll["call_s"]
                for s, mse in enumerate(common.group_mse(roll)):
                    rows.append({"steps": k, "mode": mode, "sample": s, "episode": i, "n_steps": roll["steps"],
                                 "n_calls": len(roll["call_s"]), "mse": mse})
                if i == all_ids[0] and mode == modes[0]:
                    # One trace for the figures: the right arm of the first episode, noise sample 0.
                    traces[str(k)] = {"gt": roll["gt"]["right_arm"].round(4).tolist(),
                                      "pred": roll["pred"]["right_arm"][0].round(4).tolist()}
        print(f"[openloop] {tag} episode {i} done, {time.time() - t0:.0f} s", flush=True)
    wall = time.time() - t0
    result = {
        "source": "openloop.run", "tag": tag, "dataset": dataset_name, "model": pins.portable(model) if model else pins.MODEL_REPO,
        "statistics": stats or "model",
        "env": common.env_info(), "groups": list(pins.ACTION_GROUPS),
        "episodes": ids, "instructions": instructions, "wrong_instructions": wrong,
        "denoising_steps": steps, "samples": samples, "modes": modes, "max_steps": max_steps,
        "rows": rows, "trace_right_arm": traces,
        "work": {"shards": 1, "load_s": round(load_s, 1), "wall_s": round(wall, 1), "policy_calls": len(call_s),
                 "chunks": len(call_s) * samples, "call_ms_median": round(1000 * float(np.median(call_s)), 2)
                 if call_s else None},
    }
    common.write_json(out, result)
    return result


def merge(out: str, parts: list[str]) -> dict:
    """One results file from the shards of one evaluation (each shard holds other episodes)."""
    res = [json.loads(Path(p).read_text()) for p in parts]
    first = res[0]
    for r in res[1:]:
        for key in ("tag", "dataset", "model", "statistics", "denoising_steps", "samples", "modes", "max_steps"):
            assert r[key] == first[key], (key, r[key], first[key])
    merged = {k: v for k, v in first.items() if k not in ("rows", "episodes", "instructions", "wrong_instructions",
                                                          "trace_right_arm", "work")}
    merged["episodes"] = sorted(e for r in res for e in r["episodes"])
    assert len(merged["episodes"]) == len(set(merged["episodes"])), "shards overlap"
    merged["instructions"] = {k: v for r in res for k, v in r["instructions"].items()}
    merged["wrong_instructions"] = {k: v for r in res for k, v in r["wrong_instructions"].items()}
    merged["rows"] = sorted((row for r in res for row in r["rows"]),
                            key=lambda x: (x["episode"], x["steps"], x["mode"], x["sample"]))
    merged["trace_right_arm"] = next((r["trace_right_arm"] for r in res if r["trace_right_arm"]), {})
    calls = sum(r["work"]["policy_calls"] for r in res)
    merged["work"] = {"shards": len(res), "wall_s_max": max(r["work"]["wall_s"] for r in res),
                      "load_s_max": max(r["work"]["load_s"] for r in res), "policy_calls": calls,
                      "chunks": sum(r["work"]["chunks"] for r in res),
                      "call_ms_median_of_shards": float(np.median([r["work"]["call_ms_median"] for r in res
                                                                   if r["work"]["call_ms_median"] is not None]))}
    common.write_json(out, merged)
    return merged


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="demo", help="demo, cansort_train, cansort_heldout or a LeRobot folder")
    ap.add_argument("--model", default=None, help="checkpoint folder; default: GR00T-N1-2B")
    ap.add_argument("--steps", type=int, nargs="+", default=[pins.DENOISING_STEPS_DEFAULT])
    ap.add_argument("--samples", type=int, default=1, help="noise samples for each observation (batch rows)")
    ap.add_argument("--modes", nargs="+", default=["correct"], choices=["correct", "empty", "wrong"])
    ap.add_argument("--episodes", type=int, default=None, help="only the first N episodes")
    ap.add_argument("--max-steps", type=int, default=None, help="only the first N steps of each episode")
    ap.add_argument("--stats", default=None, help="normalize with the statistics of this data set (e.g. cansort_train)")
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("I", "N"),
                    help="only episodes I, I+N, I+2N, ... of the selection")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", nargs="+", metavar="PART", help="merge these shard files into --out, then stop")
    a = ap.parse_args()
    if a.merge:
        merge(a.out, a.merge)
        return 0
    run(a.dataset, a.model, a.steps, a.samples, a.modes, a.episodes, a.max_steps, a.out, a.tag, tuple(a.shard), a.stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
