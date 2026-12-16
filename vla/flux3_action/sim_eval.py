"""Closed-loop evaluation in the MuJoCo task, and the summary that drives the next round of data collection.

    python -m vla.flux3_action.sim_eval run --policy root --tasks red green --seeds 10000:10100 \
        --shard 0/8 --batch 16 --out RUN/eval/zero_shot/part0.jsonl
    python -m vla.flux3_action.sim_eval run --gateway ws://127.0.0.1:8765 --delay-ms 50 --realtime ...
    python -m vla.flux3_action.sim_eval summarize --runs RUN/eval --out results/sim.json
    python -m vla.flux3_action.sim_eval failures --runs RUN/eval/mine_1 --out RUN/seeds_round2.txt

One episode: reset from the seed, then repeat until success or the step limit: render the three cameras,
ask the policy for a 32-step chunk, execute it open loop at 15 Hz. With --realtime the simulation does
not wait for the policy: during the measured latency the arm holds its last command, and the chunk
starts at the action whose time stamp the latency has reached.

With --batch N (not with --realtime or --gateway), N episodes run in lockstep: one policy call gives the chunks
of all episodes that still run. Every chunk starts from the same sampler noise, so an episode gets the
actions of a one-episode run.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from vla.flux3_action import pins

SIM_TO_KEY = dict(zip(("wrist", "left", "right"), pins.CAMERA_KEYS))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a success rate k / n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def observe_full(env) -> dict:
    """Render the three cameras now (the episode loop steps the physics without rendering)."""
    env.render = True
    try:
        return env.observe()
    finally:
        env.render = False


def rollout(env, policy, seed: int, *, realtime: bool = False, n_exec: int = pins.CHUNK,
            frames: list | None = None) -> dict:
    env.render = False
    env.reset(seed)
    policy.reset()
    hold = env.state().astype(np.float32)
    latencies, server = [], []
    done = env.success() or env.t >= env.max_steps
    images = getattr(policy, "needs_images", True)
    while not done:
        obs = observe_full(env) if images or frames is not None else env.observe()
        if frames is not None:
            frames.append(obs["left"])
        req = {"images": {SIM_TO_KEY[c]: obs[c] for c in SIM_TO_KEY} if images else {},
               "state": obs["state"], "task": env.instruction}
        t = time.perf_counter()
        chunk = np.asarray(policy.predict(req), dtype=np.float32)
        dt = time.perf_counter() - t
        latencies.append(dt)
        if getattr(policy, "last", None):
            server.append(policy.last.get("server_s"))
        start = 0
        if realtime:
            start = min(math.ceil(dt * pins.FPS), n_exec)
            for _ in range(start):
                _, done = env.step(hold)
                if done:
                    break
        for a in chunk[start:n_exec]:
            if done:
                break
            _, done = env.step(a)
            hold = a
            if frames is not None:
                frames.append(observe_full(env)["left"])
    return {"seed": seed, "task": env.task, "success": bool(env.success()), "steps": int(env.t),
            "chunks": len(latencies), "latency_s": latencies, "server_s": server}


def rollout_batch(envs: list, policy, jobs: list[tuple[str, int]], *, n_exec: int = pins.CHUNK,
                  frames: list | None = None) -> list[dict]:
    """The episodes of `jobs` in lockstep, envs[i] runs jobs[i]; frames collects the left camera of episode 0."""
    for env, (_, seed) in zip(envs, jobs):
        env.render = False
        env.reset(seed)
    policy.reset()
    latencies = [[] for _ in jobs]
    sizes = []
    done = [env.success() or env.t >= env.max_steps for env in envs]
    images = getattr(policy, "needs_images", True)
    while not all(done):
        active = [i for i, d in enumerate(done) if not d]
        reqs = []
        for i in active:
            obs = observe_full(envs[i]) if images or (frames is not None and i == 0) else envs[i].observe()
            if frames is not None and i == 0:
                frames.append(obs["left"])
            reqs.append({"images": {SIM_TO_KEY[c]: obs[c] for c in SIM_TO_KEY} if images else {},
                         "state": obs["state"], "task": envs[i].instruction})
        t = time.perf_counter()
        chunks = np.asarray(policy.predict_batch(reqs), dtype=np.float32)
        dt = time.perf_counter() - t
        sizes.append(len(active))
        for i, chunk in zip(active, chunks):
            latencies[i].append(dt)
            for a in chunk[:n_exec]:
                _, done[i] = envs[i].step(a)
                if frames is not None and i == 0:
                    frames.append(observe_full(envs[i])["left"])
                if done[i]:
                    break
    return [{"seed": seed, "task": task, "success": bool(env.success()), "steps": int(env.t),
             "chunks": len(latencies[i]), "latency_s": latencies[i], "server_s": [], "batch_sizes": sizes}
            for i, (env, (task, seed)) in enumerate(zip(envs, jobs))]


class HoldPolicy:
    """Lower bound: repeat the current state as the command."""
    name = "hold"
    needs_images = False

    def reset(self) -> None:
        pass

    def predict(self, obs: dict) -> np.ndarray:
        return np.repeat(np.asarray(obs["state"], np.float32)[None], pins.CHUNK, axis=0)

    def predict_batch(self, observations: list[dict]) -> np.ndarray:
        return np.stack([self.predict(o) for o in observations])


def make_policy(args):
    if args.gateway:
        from vla.flux3_action.gateway import Client

        return Client(args.gateway, delay_s=args.delay_ms / 1000.0)
    if args.policy == "hold":
        return HoldPolicy()
    from vla.flux3_action import runner

    p = runner.load_adapter(args.adapter) if args.adapter else runner.load(args.policy)
    p.set_sampler(args.steps, args.guidance, args.guidance_action)
    return p


def write_video(frames: list, path: Path) -> None:
    import av

    with av.open(str(path), "w") as out:
        s = out.add_stream("libx264", rate=int(pins.FPS))
        s.height, s.width = frames[0].shape[:2]
        s.pix_fmt = "yuv420p"
        for f in frames:
            out.mux(s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
        out.mux(s.encode())


def run(args) -> None:
    from vla.flux3_action.sim import FrankaBowlEnv

    a, b = (int(x) for x in args.seeds.split(":"))
    jobs = [(t, s) for t in args.tasks for s in range(a, b)]
    if args.seeds_file:
        jobs = [(t, int(s)) for t, s in (line.split() for line in Path(args.seeds_file).read_text().splitlines()
                                         if line.strip())]
    i, n = (int(x) for x in args.shard.split("/"))
    jobs = jobs[i::n]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():  # resume: skip the episodes that a previous run wrote
        done = {(r["task"], r["seed"]) for r in map(json.loads, args.out.read_text().splitlines()) if r}
        jobs = [job for job in jobs if job not in done]
    if not jobs:
        return  # nothing to do: do not load a policy
    if args.policy == "expert":  # upper reference: the scripted expert with true object poses, CPU only
        from vla.flux3_action.sim import run_expert

        with open(args.out, "a") as f:
            for task, seed in jobs:
                env = FrankaBowlEnv(task, seed=seed, max_steps=args.max_steps, render=False)
                env.reset(seed)
                t0 = time.perf_counter()
                _, _, ok = run_expert(env, noise=0.0, seed=seed, reset=False)
                f.write(json.dumps({"seed": seed, "task": task, "success": bool(ok), "steps": int(env.t),
                                    "chunks": 0, "latency_s": [], "server_s": [], "label": args.label,
                                    "realtime": False, "delay_ms": 0.0,
                                    "wall_s": time.perf_counter() - t0}) + "\n")
        return
    policy = make_policy(args)
    batch = 1 if args.realtime or args.gateway else args.batch
    pool: dict[str, list] = defaultdict(list)  # task -> envs, reused across groups

    def env_for(task: str, k: int):
        while len(pool[task]) <= k:
            pool[task].append(FrankaBowlEnv(task, seed=0, max_steps=args.max_steps, render=False))
        return pool[task][k]

    try:
        with open(args.out, "a") as f:
            for g in range(0, len(jobs), batch):
                group = jobs[g:g + batch]
                frames = [] if g < args.videos else None
                t0 = time.perf_counter()
                if batch == 1:
                    task, seed = group[0]
                    results = [rollout(env_for(task, 0), policy, seed, realtime=args.realtime, frames=frames)]
                else:
                    count: dict[str, int] = defaultdict(int)
                    envs = []
                    for task, _ in group:
                        envs.append(env_for(task, count[task]))
                        count[task] += 1
                    results = rollout_batch(envs, policy, group, frames=frames)
                wall = time.perf_counter() - t0
                for r in results:
                    r.update(label=args.label, realtime=args.realtime, delay_ms=args.delay_ms, wall_s=wall,
                             group_size=len(group))
                    f.write(json.dumps(r) + "\n")
                    print(f"[eval] {args.label} {r['task']} seed {r['seed']} success {r['success']} steps {r['steps']} "
                          f"chunks {r['chunks']} group {len(group)} {wall:.1f}s", flush=True)
                f.flush()
                if frames:
                    task, seed = group[0]
                    write_video(frames, args.out.with_name(f"{args.out.stem}_{task}_{seed}.mp4"))
    finally:
        if hasattr(policy, "close"):
            policy.close()


def load_runs(root: Path) -> list[dict]:
    rows = []
    for p in sorted(root.rglob("*.jsonl")):
        rows += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return rows


def summarize(rows: list[dict]) -> dict:
    groups: dict = defaultdict(list)
    for r in rows:
        groups[(r["label"], r["task"])].append(r)
        groups[(r["label"], "all")].append(r)
    out = {}
    for (label, task), rs in sorted(groups.items()):
        k, n = sum(r["success"] for r in rs), len(rs)
        lat = np.concatenate([r["latency_s"] for r in rs]) if rs else np.zeros(0)
        entry = {"n": n, "success": k, "rate": k / n if n else None, "wilson95": wilson(k, n),
                 "steps_mean": float(np.mean([r["steps"] for r in rs])),
                 "chunk_latency_s": {"n": int(lat.size), "p50": float(np.percentile(lat, 50)),
                                     "p95": float(np.percentile(lat, 95))} if lat.size else None}
        sizes = [x for r in rs for x in r.get("batch_sizes", [])]
        if sizes:  # in lockstep runs a latency is the time of one call for this many episodes
            entry["calls_batch_mean"] = float(np.mean(sizes))
        srv = [x for r in rs for x in r.get("server_s", []) if x is not None]
        if srv:
            entry["server_s"] = {"p50": float(np.percentile(srv, 50)), "p95": float(np.percentile(srv, 95))}
        out.setdefault(label, {})[task] = entry
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--policy", help="root, gd, sd, fp8r, hold or expert")
    src.add_argument("--adapter", help="LeRobot LoRA checkpoint folder")
    src.add_argument("--gateway", help="ws://host:port of vla.flux3_action.gateway")
    r.add_argument("--delay-ms", type=float, default=0.0, help="emulated network delay per round trip")
    r.add_argument("--realtime", action="store_true", help="the simulation runs on while the policy answers")
    r.add_argument("--tasks", nargs="+", default=["red", "green"])
    r.add_argument("--seeds", default="10000:10100", help="A:B, the same range for each task")
    r.add_argument("--seeds-file", help="lines 'task seed'; replaces --tasks and --seeds")
    r.add_argument("--shard", default="0/1")
    r.add_argument("--max-steps", type=int, default=300)
    r.add_argument("--steps", type=int)
    r.add_argument("--guidance", type=float)
    r.add_argument("--guidance-action", type=float)
    r.add_argument("--videos", type=int, default=0, help="save an MP4 of the first episode of each of the first N groups")
    r.add_argument("--batch", type=int, default=1, help="episodes in lockstep per policy call")
    r.add_argument("--label", required=True)
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--runs", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--tb-run", help="also write the success rates into this TensorBoard run")
    s.add_argument("--tb-step", type=int, default=0, help="training step of the evaluated adapter")
    s.add_argument("--tb-output-dir", default=".", help="training output folder (used without TENSORBOARD_ROOT)")
    fl = sub.add_parser("failures")
    fl.add_argument("--runs", type=Path, required=True)
    fl.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args)
    elif args.cmd == "summarize":
        table = summarize(load_runs(args.runs))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(table, indent=1))
        if args.tb_run:
            from vla.flux3_action.train import log_eval

            log_eval(table, args.tb_run, args.tb_step, args.tb_output_dir)
        for label, tasks in table.items():
            for task, e in tasks.items():
                lo, hi = e["wilson95"]
                lat = e["chunk_latency_s"] or {}
                print(f"{label:28s} {task:6s} {e['success']:4d}/{e['n']:<4d} {e['rate']:.3f} [{lo:.3f}, {hi:.3f}] "
                      f"p50 {lat.get('p50', float('nan')):.3f}s p95 {lat.get('p95', float('nan')):.3f}s")
    else:
        rows = [r for r in load_runs(args.runs) if not r["success"]]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(f"{r['task']} {r['seed']}\n" for r in sorted(rows, key=lambda r: (r["task"], r["seed"]))))
        print(f"[failures] {len(rows)} failed episodes -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
