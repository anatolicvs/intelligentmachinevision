"""Stage A: the upstream MetaWorld experiment, seeded and pinned (ours).

  python -m vla.nemotron_vla.metaworld_stage collect --out DIR          # scripted experts, 8 tasks x 30 episodes
  python -m vla.nemotron_vla.metaworld_stage eval --checkpoint FILE --out DIR

collect follows upstream collect_multitask.py (collect_multitask_demonstrations): MT1 environment of each task
with seed 42, camera corner2, the scripted policy of MetaWorld, at most 150 steps, the episode ends at success.
The frame is flipped upside down (OpenGL rows) as upstream does, then resized to 224 x 224 (encoders.prepare_image).

eval runs four protocols. An episode counts as a success if MetaWorld reports success at any step within 150
steps, as in upstream utils.py (evaluate_nemotron_vla) and notebook cell 28:
  cell27     push-v3, seed 42, 10 episodes (notebook cell 27). These are the start states of the first 10
             training episodes of push-v3.
  cell28     seed 42, one episode for each task, plus push-v3 with the instruction "move the red block forward"
             (notebook cell 28). Each start state is the start state of the first training episode of that task.
  heldout    seed 1000, 20 episodes for each task: start states that the training data does not contain.
  novel      the held-out episodes of push-v3 with the instruction that training did not use.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

from . import data, encoders, pins


def make_env(task: str, seed: int):
    import gymnasium as gym
    import metaworld  # noqa: F401  (registers the environments)

    return gym.make("Meta-World/MT1", env_name=task, seed=seed, render_mode="rgb_array",
                    camera_name=pins.METAWORLD_CAMERA)


def frame(env) -> np.ndarray:
    return encoders.prepare_image(np.flipud(env.render()).copy())


def cmd_collect(args) -> int:
    from metaworld.policies import ENV_POLICY_MAP

    out = pathlib.Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    tasks = list(pins.METAWORLD_TASKS)
    records, idx = [], 0
    for ti, task in enumerate(tasks):
        env = make_env(task, pins.METAWORLD_COLLECT_SEED)
        expert = ENV_POLICY_MAP[task]()
        for e in range(args.episodes):
            obs, info = env.reset()
            imgs, obs_log, act_log, success, start = [], [], [], False, time.time()
            for _ in range(pins.METAWORLD_MAX_STEPS):
                a = np.asarray(expert.get_action(obs), np.float32)
                imgs.append(frame(env))
                obs_log.append(np.asarray(obs, np.float32).ravel())
                act_log.append(a)
                obs, _, term, trunc, info = env.step(a)
                success = int(info.get("success", 0)) == 1
                if term or trunc or success:
                    break
            n = len(act_log)
            arrays = {"images_corner2": np.stack(imgs), "obs": np.stack(obs_log), "actions": np.stack(act_log),
                      "instruction_id": np.full(n, ti, np.int32), "step": np.arange(n, dtype=np.int32)}
            r = {"episode": idx, "task": task, "steps": n, "success": success,
                 "seconds": round(time.time() - start, 2)}
            r["digest"] = data.save(out / "episodes" / f"ep_{idx:04d}.npz", arrays, dict(r))
            r["physics_digest"] = data.digest({"obs": arrays["obs"], "actions": arrays["actions"]})
            records.append(r)
            idx += 1
        env.close()
        ok = sum(r["success"] for r in records if r["task"] == task)
        print(f"[collect] {task:18s} {ok}/{args.episodes} expert successes, "
              f"{sum(r['steps'] for r in records if r['task'] == task)} steps", flush=True)
    import hashlib
    meta = {
        "suite": "metaworld", "tasks": tasks, "instructions": [pins.METAWORLD_TASKS[t] for t in tasks],
        "cameras": ["corner2"], "seed": pins.METAWORLD_COLLECT_SEED, "max_steps": pins.METAWORLD_MAX_STEPS,
        "episodes": records,
        "digest": hashlib.sha256("\n".join(r["digest"] for r in records).encode()).hexdigest(),
        "physics_digest": hashlib.sha256("\n".join(r["physics_digest"] for r in records).encode()).hexdigest(),
    }
    (out / "demos.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[collect] {len(records)} episodes, {sum(r['steps'] for r in records)} steps, "
          f"physics digest {meta['physics_digest'][:16]} -> {out}")
    return 0


def run(env, pol, instruction: str, seed: int, keep_frames: bool) -> dict:
    obs, info = env.reset()
    pol.reset(instruction, seed)
    frames, success, steps, start = [], False, 0, time.time()
    for _ in range(pins.METAWORLD_MAX_STEPS):
        img = frame(env)
        if keep_frames:
            frames.append(img)
        a = pol.act({"corner2": img}, np.asarray(obs, np.float32).ravel())
        obs, _, term, trunc, info = env.step(a)
        steps += 1
        success = int(info.get("success", 0)) == 1
        if term or trunc or success:
            break
    return {"success": success, "steps": steps, "seconds": round(time.time() - start, 2), "frames": frames}


def cmd_eval(args) -> int:
    from . import policy

    pol = policy.VLAPolicy(args.checkpoint)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result, videos = {"checkpoint": str(args.checkpoint), "protocols": {}}, {}
    novel = list(pins.METAWORLD_NOVEL.items())
    plans = {
        "cell27": (pins.METAWORLD_COLLECT_SEED, 10, [("push-v3", pins.METAWORLD_TASKS["push-v3"])]),
        "cell28": (pins.METAWORLD_COLLECT_SEED, 1, list(pins.METAWORLD_TASKS.items()) + novel),
        "heldout": (pins.METAWORLD_EVAL_SEED, args.episodes, list(pins.METAWORLD_TASKS.items())),
        "novel": (pins.METAWORLD_EVAL_SEED, args.episodes, novel),
    }
    for proto, (seed, n, items) in plans.items():
        block = {}
        for task, text in items:
            key = task if text == pins.METAWORLD_TASKS.get(task) else f"{task} (new instruction)"
            env = make_env(task, seed)
            eps = []
            for e in range(n):
                r = run(env, pol, text, seed * 1000 + e, keep_frames=(proto == "heldout" and e == 0))
                if r["frames"]:
                    videos[task] = np.stack(r.pop("frames"))
                r.pop("frames", None)
                eps.append(r)
            env.close()
            k = sum(r["success"] for r in eps)
            block[key] = {"task": task, "instruction": text, "episodes": n, "success": k, "rate": k / n,
                          "wilson95": data.wilson(k, n), "runs": eps}
            print(f"[eval] {proto:8s} {task:18s} {k}/{n} \"{text}\"", flush=True)
        k = sum(b["success"] for b in block.values())
        m = sum(b["episodes"] for b in block.values())
        block["all"] = {"episodes": m, "success": k, "rate": k / max(1, m), "wilson95": data.wilson(k, m)}
        result["protocols"][proto] = block
        print(f"[eval] {proto}: {k}/{m} wilson95 [{block['all']['wilson95'][0]:.2f}, {block['all']['wilson95'][1]:.2f}]")
    (out / "metaworld_eval.json").write_text(json.dumps(result, indent=1) + "\n")
    np.savez_compressed(out / "metaworld_frames.npz", **videos)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=pins.METAWORLD_EPISODES)
    p = sub.add_parser("eval")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=pins.METAWORLD_EVAL_EPISODES)
    args = parser.parse_args()
    return {"collect": cmd_collect, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
