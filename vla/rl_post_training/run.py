"""RL post-training of the Nemotron-VLA head in the SO-101 scene: the driver (ours).

    python -m vla.rl_post_training.run --algo grpo --mode async --seed 0 --out DIR      # Ray, one node
    python -m vla.rl_post_training.run --algo gdpo --mode sync  --seed 0 --out DIR      # Ray, lockstep batches
    python -m vla.rl_post_training.run --algo grpo --mode local --env-actors 4 --out DIR   # one process (Kaggle)

Run the Ray modes with the policy overlay ($RL/venv_policy/bin/python); the env actors start in the simulator
overlay ($RL/venv_sim/bin/python, Ray runtime_env "py_executable"). The local mode needs one environment that
holds both the simulator and the policy (the Kaggle notebook builds one).

Actors of a Ray run:
  N env actors (CPU)        so101_sim.Scene; one episode at a time; ask the inference actor for each action
  1 inference actor (GPU)   RADIO + the chain policy; dynamic batching (async) or lockstep batching (sync)
  1 learner (GPU)           decoupled PPO-clip on the chains; versioned weights
  driver (this process)     episode plan, groups, advantages (GRPO or GDPO), weight broadcast, metrics,
                            checkpoints, fault injection

async: collection never waits for the learner, but it may run at most max_lag batches ahead of it. Episodes can
       carry weights of several versions; each sample stores its version; the learner corrects with truncated
       importance weights.
sync:  collect one batch with fixed weights (lockstep: one GPU call for all active env actors at each step),
       then update, then broadcast. Same seed, same hardware: the same digest.

Outputs in --out: config.json, log.jsonl (one row for each update), episodes.jsonl, state.pt (resume),
policy.pt (train.py format: serve.py and the deploy protocol load it), run.json, prometheus.txt.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import numpy as np

from vla.nemotron_vla import pins as nv

from . import algorithms, pins
from .env_worker import noise_seed

KEEP_ENV = ("PYTHONPATH", "NEMOTRON_VLA_ROOT", "RL_POST_TRAINING_ROOT", "NVLA_RUN", "IMV_DATA", "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "MUJOCO_GL", "PYOPENGL_PLATFORM",
            "CUBLAS_WORKSPACE_CONFIG", "PYTHONNOUSERSITE", "MUJOCO_EGL_DEVICE_ID", "RL_TRACE")


def gpu_sample() -> dict | None:
    """Memory and utilization of this run's GPU (the first CUDA_VISIBLE_DEVICES id), from nvidia-smi."""
    gid = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not gid.isdigit():
        return None
    try:
        out = subprocess.run(["nvidia-smi", f"--id={gid}", "--query-gpu=memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        used, total, util = (float(x) for x in out.strip().split(","))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    return {"memory_used_mib": used, "memory_total_mib": total, "util_percent": util}


def percentiles(x, qs=(50, 95, 99)) -> dict:
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return {}
    return {f"p{q}": float(np.percentile(x, q)) for q in qs} | {"mean": float(x.mean()), "n": int(x.size)}


class Plan:
    """The episode plan: group n = reset seed TRAIN_SEED + n, goal left for even n and right for odd n."""

    def __init__(self, run_seed: int, group_size: int, noise_shape: tuple[int, int], max_steps: int | None = None):
        self.run_seed, self.G, self.noise_shape = int(run_seed), int(group_size), list(noise_shape)
        self.max_steps = max_steps

    def group(self, n: int) -> list[dict]:
        goal = pins.TRAIN_GOALS[n % len(pins.TRAIN_GOALS)]
        return [{"group": n, "member": j, "seed": pins.TRAIN_SEED + n, "goal": goal,
                 "instruction": pins.TRAIN_TEXTS[goal], "noise_seed": noise_seed(self.run_seed, n, j),
                 "noise_shape": self.noise_shape, "max_steps": self.max_steps} for j in range(self.G)]


def batch_record(groups: list[list[dict]], algo: str, eps: float) -> tuple[dict, np.ndarray]:
    """Rewards, advantages and statistics of one batch. groups: B lists of G episode metas (member order)."""
    r = np.array([[[m["rewards"][k] for k in pins.REWARD_NAMES] for m in g] for g in groups])     # (B, G, K)
    adv = algorithms.advantages(algo, r, eps)
    succ = np.array([[m["success"] for m in g] for g in groups], float)
    goals = [g[0]["spec"]["goal"] for g in groups]
    vec = collections.Counter("".join(str(int(v)) for v in row) for row in r.reshape(-1, r.shape[-1]))
    rec = {"reward_means": {k: float(r[..., i].mean()) for i, k in enumerate(pins.REWARD_NAMES)},
           "success_rate": float(succ.mean()),
           "success_by_goal": {g: float(succ[[i for i, x in enumerate(goals) if x == g]].mean())
                               for g in sorted(set(goals))},
           "reward_vectors": dict(sorted(vec.items())),
           "groups_with_zero_spread": int(sum(np.ptp(r[i].sum(-1)) == 0 for i in range(len(r)))),
           "advantage": {"mean": float(adv.mean()), "std": float(adv.std()), "abs_max": float(np.abs(adv).max())},
           "collapse": {k: v for k, v in algorithms.collapse_counts(r, eps).items()
                        if k != "grpo_collapsed_pairs_by_rewards"},
           "collapse_examples": algorithms.collapse_counts(r, eps)["grpo_collapsed_pairs_by_rewards"],
           "rewards": r.astype(int).tolist(), "groups": [g[0]["spec"]["group"] for g in groups]}
    return rec, adv


class Driver:
    def __init__(self, args):
        self.args = args
        self.out = pathlib.Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cfg = dict(pins.RL)
        for k in ("group_size", "groups_per_batch", "iterations", "lr", "epochs", "minibatches", "clip", "max_lag"):
            v = getattr(args, k)
            if v is not None:
                self.cfg[k] = v
        self.B, self.G = self.cfg["groups_per_batch"], self.cfg["group_size"]
        self.iteration = 0
        self.next_group = 0
        self.t_start = None
        self.env_steps = 0
        self.episode_log = open(self.out / "episodes.jsonl", "a")
        self.rows: list[dict] = []
        self.infer_stats = {"batch_sizes": [], "latency": [], "batch_seconds": []}
        self.fault: dict = {}
        self.digest = hashlib.sha256()
        self.metrics = None
        if args.mode != "local":               # the local mode (Kaggle) needs no prometheus_client
            from .metrics import Metrics
            self.metrics = Metrics(port=args.metrics_port, labels={"run": self.out.name, "mode": args.mode,
                                                                   "algo": args.algo})

    # ---- setup ---------------------------------------------------------------------------------------
    def config(self) -> dict:
        a = self.args
        return {"algo": a.algo, "mode": a.mode, "seed": a.seed, "checkpoint": pathlib.Path(a.checkpoint).name,
                "env_actors": a.env_actors, "max_batch": a.max_batch, "max_wait_ms": a.max_wait_ms,
                "radio_precision": a.radio_precision,
                "sigma_min": pins.SIGMA_MIN, "rl": self.cfg, "fault_at": a.fault_at,
                "episode_steps": a.episode_steps or int(round(pins.EPISODE_SECONDS / 0.02)),
                "train_seed": pins.TRAIN_SEED,
                "reward_names": list(pins.REWARD_NAMES), "lift_height": pins.LIFT_HEIGHT,
                "metrics_port": self.metrics.port if self.metrics else None, "ray_version": pins.RAY_VERSION}

    def start_ray(self):
        import ray
        import torch

        from .env_worker import EnvWorker
        from .inference import InferenceActor
        from .learner import Learner

        a = self.args
        env = {k: os.environ[k] for k in KEEP_ENV if k in os.environ}
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        sim_env = dict(env, MKL_CBWR="COMPATIBLE", ATEN_CPU_CAPABILITY="default")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        if visible.isdigit() and "MUJOCO_EGL_DEVICE_ID" not in sim_env:
            sim_env["MUJOCO_EGL_DEVICE_ID"] = visible       # render on the run's own GPU (a physical CUDA id)
        gpus = a.gpus if a.gpus is not None else torch.cuda.device_count()
        tag = f"{os.getuid()}_{os.environ.get('SLURM_JOB_ID', 'x')}_{os.getpid()}"
        ray.init(address="local", num_cpus=a.env_actors + 6, num_gpus=gpus, include_dashboard=False,
                 _temp_dir=f"/tmp/rlpt_{tag}", log_to_driver=True, runtime_env={"env_vars": env})
        share = 1.0 if gpus >= 2 else 0.5 * gpus
        mode = "lockstep" if a.mode == "sync" else "dynamic"
        self.infer = ray.remote(num_gpus=share, num_cpus=2, max_concurrency=1000)(InferenceActor).remote(
            str(a.checkpoint), pins.SIGMA_MIN, mode, a.max_batch, a.max_wait_ms, "cuda" if gpus else "cpu",
            a.radio_precision == "tf32")
        self.learner = ray.remote(num_gpus=share, num_cpus=2)(Learner).remote(
            str(a.checkpoint), self.cfg, pins.SIGMA_MIN, a.seed, "cuda" if gpus else "cpu")
        Env = ray.remote(num_cpus=1, max_restarts=-1, max_task_retries=0)(EnvWorker)
        opts = {"runtime_env": {"py_executable": a.sim_python, "env_vars": sim_env}} if a.sim_python else \
            {"runtime_env": {"env_vars": sim_env}}
        self.envs = [Env.options(**opts).remote(i) for i in range(a.env_actors)]
        t = time.time()
        infos = ray.get([e.info.remote() for e in self.envs])
        self.pids = {i["worker"]: i["pid"] for i in infos}
        _, self.n_params = ray.get([self.infer.ping.remote(), self.learner.n_params.remote()])
        print(f"[run] ray {ray.__version__}: {len(self.envs)} env actors ready in {time.time() - t:.1f}s, "
              f"{gpus} GPU(s), head {self.n_params} weights", flush=True)

    def resume(self):
        import ray
        import torch

        st_path = self.out / "state.pt"
        if not (self.args.resume and st_path.is_file()):
            for name in ("log.jsonl", "episodes.jsonl"):
                (self.out / name).write_text("")
            return
        st = torch.load(st_path, map_location="cpu", weights_only=True)
        ray.get(self.learner.load_state.remote(st["learner"]))
        version, sd = ray.get(self.learner.weights.remote())
        ray.get(self.infer.set_weights.remote(version, sd))
        self.iteration, self.next_group, self.env_steps = st["iteration"], st["next_group"], st["env_steps"]
        self.digest = hashlib.sha256(bytes.fromhex(st["digest_seed"]))
        rows = [json.loads(x) for x in (self.out / "log.jsonl").read_text().splitlines() if x.strip()]
        self.rows = [r for r in rows if r["iteration"] < self.iteration]
        (self.out / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        print(f"[run] resumed at iteration {self.iteration}, version {version}, group {self.next_group}", flush=True)

    def save_state(self):
        import ray
        import torch

        st = {"learner": ray.get(self.learner.state.remote()), "iteration": self.iteration,
              "next_group": self.next_group, "env_steps": self.env_steps,
              "digest_seed": hashlib.sha256(self.digest.hexdigest().encode()).hexdigest()}
        tmp = self.out / "state.pt.part"
        torch.save(st, tmp)
        tmp.replace(self.out / "state.pt")

    # ---- bookkeeping -------------------------------------------------------------------------------------
    def episode_done(self, meta: dict):
        self.env_steps += meta["steps"]
        if self.metrics:
            self.metrics.episode(meta["steps"])
        rec = {k: meta[k] for k in ("worker", "pid", "steps", "rewards", "success", "versions", "seconds",
                                    "env_seconds", "round_trip_ms_mean", "physics_digest", "chain_digest")}
        rec.update(group=meta["spec"]["group"], member=meta["spec"]["member"], goal=meta["spec"]["goal"],
                   seed=meta["spec"]["seed"], cube=meta["outcome"]["cube"], nearest=meta["outcome"]["nearest"],
                   iteration=self.iteration)
        if "trace" in meta:
            rec["trace"] = meta["trace"]
        self.episode_log.write(json.dumps(rec) + "\n")

    def pull_inference_stats(self) -> dict:
        import ray
        st = ray.get(self.infer.stats.remote(True))
        for k in self.infer_stats:
            self.infer_stats[k].extend(st[k])
        self.metrics.inference(st)
        self.gpu_name = st["gpu"]
        return {"batches": len(st["batch_sizes"]), "batch_size": percentiles(st["batch_sizes"]),
                "latency_ms": {k: (v * 1000 if k != "n" else v) for k, v in percentiles(st["latency"]).items()},
                "batch_ms": {k: (v * 1000 if k != "n" else v) for k, v in percentiles(st["batch_seconds"]).items()}}

    def finish_iteration(self, rec: dict, learner_stats: dict, t_prev: float, steps_prev: int, metas: list):
        now = time.time()
        for g in metas:
            for m in g:
                self.digest.update((m["physics_digest"] + m["chain_digest"]).encode())
        self.digest.update(learner_stats["weights_digest"].encode())
        row = {"iteration": self.iteration, "time": round(now - self.t_start, 3),
               "iter_seconds": round(now - t_prev, 3), "env_steps": self.env_steps,
               "env_steps_per_second": (self.env_steps - steps_prev) / max(1e-9, now - t_prev),
               **{k: v for k, v in rec.items() if k not in ("rewards",)}, "rewards": rec["rewards"],
               "learner": learner_stats, "inference": self.pull_inference_stats(), "gpu_sample": gpu_sample()}
        self.rows.append(row)
        with open(self.out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        self.episode_log.flush()
        self.metrics.iteration(row)
        rm = row["reward_means"]
        print(f"[run] it {self.iteration:3d} v{learner_stats['version']} {row['iter_seconds']:6.1f}s "
              f"{row['env_steps_per_second']:7.0f} steps/s success {row['success_rate']:.3f} "
              f"lift {rm['lift']:.2f} side {rm['side']:.2f} place {rm['place']:.2f} "
              f"kl {learner_stats['approx_kl']:.4f} clip {learner_stats['clip_frac']:.3f} "
              f"stale {learner_stats['staleness']} batch p50 {row['inference']['batch_size'].get('p50', 0):.0f} "
              f"lat p95 {row['inference']['latency_ms'].get('p95', 0):.1f}ms", flush=True)
        self.iteration += 1
        if self.args.save_every and self.iteration % self.args.save_every == 0:
            self.save_state()
        if self.args.export_every and self.iteration % self.args.export_every == 0 \
                and self.iteration < self.cfg["iterations"]:
            import ray
            ray.get(self.learner.export.remote(str(self.out / f"policy_it{self.iteration:03d}.pt"),
                                               f"{self.out.name}_it{self.iteration:03d}", self.config()))

    def broadcast(self):
        import ray
        version, sd = ray.get(self.learner.weights.remote())
        ray.get(self.infer.set_weights.remote(version, sd))

    # ---- fault injection ---------------------------------------------------------------------------------
    def maybe_fault(self):
        if self.args.fault_at is None or self.fault or self.iteration != self.args.fault_at:
            return
        victim = 0
        pid = self.pids[victim]
        self.fault = {"worker": victim, "pid": pid, "iteration": self.iteration, "t_kill": time.time()}
        os.kill(pid, signal.SIGKILL)
        print(f"[run] fault: SIGKILL to env actor {victim} (pid {pid}) at iteration {self.iteration}", flush=True)

    # ---- the async loop ----------------------------------------------------------------------------------
    def run_async(self):
        import ray
        from ray.exceptions import RayActorError

        cfg, B = self.cfg, self.B
        idle = collections.deque(range(len(self.envs)))
        pending: dict = {}           # meta ref -> (worker, spec, arrays ref)
        probes: dict = {}            # info ref -> worker (a restarted actor answers)
        queue: collections.deque = collections.deque()
        groups: dict = collections.defaultdict(dict)
        complete: collections.deque = collections.deque()
        learner_ref, learner_batch = None, None
        updates_started = self.iteration
        generated = self.next_group
        t_prev, steps_prev = time.time(), self.env_steps
        while self.iteration < cfg["iterations"]:
            f = self.fault
            if f and "t_first_episode" not in f and updates_started >= cfg["iterations"] - 1 \
                    and f.get("extra_updates", 0) < 30:   # the fault test runs on until the restarted actor works
                cfg["iterations"] += 1
                f["extra_updates"] = f.get("extra_updates", 0) + 1
            allowed = (updates_started + cfg["max_lag"]) * B
            while generated < allowed and len(queue) < 2 * len(self.envs):
                queue.extend(self.plan.group(generated))
                generated += 1
            self.next_group = generated
            while idle and queue:
                w = idle.popleft()
                spec = queue.popleft()
                meta_ref, arr_ref = self.envs[w].run_episode.options(num_returns=2).remote(spec, self.infer)
                pending[meta_ref] = (w, spec, arr_ref)
            waits = list(pending) + list(probes) + ([learner_ref] if learner_ref is not None else [])
            ready, _ = ray.wait(waits, num_returns=1, timeout=5.0)
            for ref in ready:
                if learner_ref is not None and ref == learner_ref:
                    stats = ray.get(ref)
                    self.broadcast()
                    rec, metas = learner_batch
                    learner_ref, learner_batch = None, None
                    self.finish_iteration(rec, stats, t_prev, steps_prev, metas)
                    t_prev, steps_prev = time.time(), self.env_steps
                    self.maybe_fault()
                elif ref in probes:
                    w = probes.pop(ref)
                    try:
                        info = ray.get(ref)
                    except RayActorError:            # still restarting: ask again shortly
                        time.sleep(0.2)
                        probes[self.envs[w].info.remote()] = w
                        continue
                    self.pids[w] = info["pid"]
                    self.fault.setdefault("t_restarted", time.time())
                    self.fault.setdefault("new_pid", info["pid"])
                    idle.append(w)
                else:
                    w, spec, arr_ref = pending.pop(ref)
                    try:
                        meta = ray.get(ref)
                    except RayActorError as error:
                        queue.appendleft(spec)
                        self.metrics.restart()
                        self.fault.setdefault("t_detected", time.time())
                        self.fault.setdefault("error", type(error).__name__)
                        self.infer.leave.remote(w)
                        probes[self.envs[w].info.remote()] = w
                        print(f"[run] env actor {w} died ({type(error).__name__}); episode {spec['group']}/"
                              f"{spec['member']} goes back to the queue", flush=True)
                        continue
                    if self.fault.get("t_restarted") and w == self.fault["worker"] and "t_first_episode" not in self.fault:
                        self.fault["t_first_episode"] = time.time()
                    self.episode_done(meta)
                    idle.append(w)
                    n = spec["group"]
                    groups[n][spec["member"]] = (meta, arr_ref)
                    if len(groups[n]) == self.G:
                        complete.append(n)
            if learner_ref is None and len(complete) >= B and self.iteration < cfg["iterations"]:
                chosen = [complete.popleft() for _ in range(B)]
                metas = [[groups[n][j][0] for j in range(self.G)] for n in chosen]
                arrs = [groups[n][j][1] for n in chosen for j in range(self.G)]
                for n in chosen:
                    del groups[n]
                rec, adv = batch_record(metas, self.args.algo, cfg["adv_eps"])
                learner_ref = self.learner.update_from.remote(adv.reshape(-1).tolist(), *arrs)
                learner_batch = (rec, metas)
                updates_started += 1

    # ---- the sync loop -----------------------------------------------------------------------------------
    def run_sync(self):
        import ray
        from ray.exceptions import RayActorError

        cfg, N = self.cfg, len(self.envs)
        t_prev, steps_prev = time.time(), self.env_steps
        while self.iteration < cfg["iterations"]:
            specs = [s for n in range(self.next_group, self.next_group + self.B) for s in self.plan.group(n)]
            self.next_group += self.B
            done = {}
            todo = list(specs)
            while todo:
                chunk, todo = todo[:N], todo[N:]
                ray.get(self.infer.begin_round.remote(list(range(len(chunk)))))
                refs = [self.envs[w].run_episode.options(num_returns=2).remote(s, self.infer)
                        for w, s in enumerate(chunk)]
                for w, (s, (mref, aref)) in enumerate(zip(chunk, refs)):
                    try:
                        meta = ray.get(mref)
                    except RayActorError:
                        self.infer.leave.remote(w)
                        todo.append(s)
                        self.metrics.restart()
                        continue
                    self.episode_done(meta)
                    done[(s["group"], s["member"])] = (meta, aref)
            metas = [[done[(n, j)][0] for j in range(self.G)] for n in range(self.next_group - self.B, self.next_group)]
            arrs = [done[(n, j)][1] for n in range(self.next_group - self.B, self.next_group) for j in range(self.G)]
            rec, adv = batch_record(metas, self.args.algo, cfg["adv_eps"])
            stats = ray.get(self.learner.update_from.remote(adv.reshape(-1).tolist(), *arrs))
            self.broadcast()
            self.finish_iteration(rec, stats, t_prev, steps_prev, metas)
            t_prev, steps_prev = time.time(), self.env_steps

    # ---- the local loop (one process, no Ray) ------------------------------------------------------------
    def run_local(self):
        import torch

        from .env_worker import EnvWorker
        from .inference import PolicyCore
        from .learner import Learner

        a = self.args
        dev = "cuda" if torch.cuda.is_available() and a.gpus != 0 else "cpu"
        core = PolicyCore(a.checkpoint, pins.SIGMA_MIN, dev, radio_tf32=a.radio_precision == "tf32")
        learner = Learner(a.checkpoint, self.cfg, pins.SIGMA_MIN, a.seed, dev)
        self.n_params = learner.n_params()
        envs = [EnvWorker(i) for i in range(a.env_actors)]
        self.t_start = time.time()
        t_prev, steps_prev = time.time(), self.env_steps
        while self.iteration < self.cfg["iterations"]:
            specs = [s for n in range(self.next_group, self.next_group + self.B) for s in self.plan.group(n)]
            self.next_group += self.B
            done = {}
            for c in range(0, len(specs), len(envs)):
                chunk = specs[c:c + len(envs)]
                reqs = {w: envs[w].begin(s) for w, s in enumerate(chunk)}
                while reqs:
                    ids = sorted(reqs)
                    t = time.perf_counter()
                    results = core.compute([reqs[w] for w in ids])
                    self.infer_stats["batch_sizes"].append(len(ids))
                    self.infer_stats["batch_seconds"].append(time.perf_counter() - t)
                    for w, res in zip(ids, results):
                        nxt = envs[w].advance(res)
                        if nxt is None:
                            meta, arrays = envs[w].finish()
                            self.episode_done(meta)
                            done[(meta["spec"]["group"], meta["spec"]["member"])] = (meta, arrays)
                            del reqs[w]
                        else:
                            reqs[w] = nxt
            groups = range(self.next_group - self.B, self.next_group)
            metas = [[done[(n, j)][0] for j in range(self.G)] for n in groups]
            rec, adv = batch_record(metas, a.algo, self.cfg["adv_eps"])
            stats = learner.update([done[(n, j)][1] for n in groups for j in range(self.G)], adv.reshape(-1))
            core.load_weights(*learner.weights())
            for g in metas:
                for m in g:
                    self.digest.update((m["physics_digest"] + m["chain_digest"]).encode())
            self.digest.update(stats["weights_digest"].encode())
            now = time.time()
            row = {"iteration": self.iteration, "time": round(now - self.t_start, 3),
                   "iter_seconds": round(now - t_prev, 3), "env_steps": self.env_steps,
                   "env_steps_per_second": (self.env_steps - steps_prev) / max(1e-9, now - t_prev),
                   **rec, "learner": stats}
            self.rows.append(row)
            with open(self.out / "log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            rm = rec["reward_means"]
            print(f"[run] it {self.iteration} {row['iter_seconds']:.1f}s success {rec['success_rate']:.3f} "
                  f"lift {rm['lift']:.2f} side {rm['side']:.2f} place {rm['place']:.2f} "
                  f"advantages {np.round(adv, 2).tolist()} kl {stats['approx_kl']:.5f}", flush=True)
            self.iteration += 1
            t_prev, steps_prev = now, self.env_steps
        self.local_learner = learner

    # ---- main --------------------------------------------------------------------------------------------
    def run(self) -> dict:
        import torch

        a = self.args
        from vla.nemotron_vla import hub
        ck = hub.load(a.checkpoint)
        T, A = ck["config"]["diffusion_T"], ck["config"]["action_dim"]
        self.plan = Plan(a.seed, self.G, (T + 1, A), a.episode_steps)
        (self.out / "config.json").write_text(json.dumps(self.config(), indent=1) + "\n")
        if a.mode == "local":
            for name in ("log.jsonl", "episodes.jsonl"):
                (self.out / name).write_text("")
            self.run_local()
            learner = self.local_learner
            digest = learner.export(self.out / "policy.pt", f"{ck['name']}_{a.algo}_local", self.config())
        else:
            import ray
            self.start_ray()
            self.resume()
            self.t_start = time.time()
            self.steps_at_start, self.iteration_at_start = self.env_steps, self.iteration
            (self.run_async if a.mode == "async" else self.run_sync)()
            self.save_state()
            digest = ray.get(self.learner.export.remote(str(self.out / "policy.pt"),
                                                        f"{ck['name']}_{a.algo}_s{a.seed}", self.config()))
        wall = time.time() - self.t_start
        own = self.env_steps - getattr(self, "steps_at_start", 0)  # a resumed run: only the steps of this process
        summary = {"config": self.config(), "iterations": self.iteration, "wall_seconds": round(wall, 2),
                   "env_steps": self.env_steps, "env_steps_per_second": own / max(1e-9, wall),
                   "resumed_at_iteration": getattr(self, "iteration_at_start", 0), "env_steps_this_process": own,
                   "trainable_parameters": self.n_params, "policy_weights_digest": digest,
                   "run_digest": self.digest.hexdigest(), "gpu": getattr(self, "gpu_name", None),
                   "inference": {"batches": len(self.infer_stats["batch_sizes"]),
                                 "batch_size": percentiles(self.infer_stats["batch_sizes"]),
                                 "batch_size_histogram": {int(k): int(v) for k, v in zip(*np.unique(
                                     self.infer_stats["batch_sizes"], return_counts=True))},
                                 "latency_ms": {k: (v * 1000 if k != "n" else v) for k, v in
                                                percentiles(self.infer_stats["latency"]).items()},
                                 "batch_ms": {k: (v * 1000 if k != "n" else v) for k, v in
                                              percentiles(self.infer_stats["batch_seconds"]).items()}},
                   "staleness": dict(sorted(sum((collections.Counter({int(k): v for k, v in
                                                                     r["learner"]["staleness"].items()})
                                                 for r in self.rows), collections.Counter()).items())),
                   "fault": self.fault_summary()}
        samples = [r["gpu_sample"] for r in self.rows if r.get("gpu_sample")]
        if samples:      # one nvidia-smi sample at the end of each update: the whole GPU, all processes on it
            mem = [x["memory_used_mib"] for x in samples]
            summary["gpu_samples"] = {"n": len(samples), "memory_used_mib_max": max(mem),
                                      "memory_used_mib_mean": float(np.mean(mem)),
                                      "memory_total_mib": samples[0]["memory_total_mib"],
                                      "util_percent_mean": float(np.mean([x["util_percent"] for x in samples]))}
        if a.mode != "local":
            try:
                (self.out / "prometheus.txt").write_text(self.metrics.scrape())
            except OSError as error:
                print(f"[run] scrape failed: {error}", flush=True)
            np.savez_compressed(self.out / "inference_raw.npz",
                                **{k: np.asarray(v, np.float32) for k, v in self.infer_stats.items()})
        (self.out / "run.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"[run] done: {self.iteration} updates, {self.env_steps} env steps in {wall:.0f}s "
              f"({summary['env_steps_per_second']:.0f}/s), digest {summary['run_digest'][:16]}, "
              f"policy {digest[:16]} -> {self.out}", flush=True)
        return summary

    def fault_summary(self) -> dict:
        f = dict(self.fault)
        if not f:
            return {}
        t0 = f["t_kill"]
        out = {"worker": f["worker"], "old_pid": f["pid"], "new_pid": f.get("new_pid"), "iteration": f["iteration"],
               "error": f.get("error"), "extra_updates": f.get("extra_updates", 0)}
        for k in ("t_detected", "t_restarted", "t_first_episode"):
            if k in f:
                out[k[2:] + "_after_s"] = round(f[k] - t0, 3)
        its = [r["iter_seconds"] for r in self.rows]
        after = [r for r in self.rows if r["iteration"] >= f["iteration"]]
        out["iterations_after_fault"] = len(after)
        if after:
            out["first_update_after_fault_seconds"] = after[0]["iter_seconds"]
        out["median_update_seconds"] = float(np.median(its)) if its else None
        out["updates_during_restart"] = sum(1 for r in self.rows if f.get("t_restarted") and
                                            t0 - self.t_start <= r["time"] <= f["t_restarted"] - self.t_start)
        return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--algo", choices=["grpo", "gdpo"], required=True)
    p.add_argument("--mode", choices=["async", "sync", "local"], default="async")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", type=pathlib.Path, default=pins.checkpoint(pins.START_CHECKPOINT))
    p.add_argument("--env-actors", type=int, default=pins.ACTORS["env_actors"])
    p.add_argument("--max-batch", type=int, default=pins.ACTORS["max_batch"])
    p.add_argument("--max-wait-ms", type=float, default=pins.ACTORS["max_wait_ms"])
    p.add_argument("--radio-precision", choices=["fp32", "tf32"], default=pins.ACTORS["radio_precision"],
                   help="matmul precision of RADIO in the rollouts; the deploy protocol always uses fp32")
    p.add_argument("--sim-python", default=os.environ.get("RL_SIM_PYTHON", ""),
                   help="python of the simulator overlay for the env actors (Ray py_executable)")
    p.add_argument("--gpus", type=int, default=None)
    p.add_argument("--episode-steps", type=int, default=None,
                   help="shorter episodes for smoke tests only; default: the 300 steps of the deploy protocol")
    p.add_argument("--iterations", type=int)
    p.add_argument("--group-size", type=int)
    p.add_argument("--groups-per-batch", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--minibatches", type=int)
    p.add_argument("--clip", type=float)
    p.add_argument("--max-lag", type=int)
    p.add_argument("--fault-at", type=int, default=None, help="kill env actor 0 after this many updates")
    p.add_argument("--metrics-port", type=int, default=0, help="0: a free port on 127.0.0.1")
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--export-every", type=int, default=0, help="also write policy_itNNN.pt every this many updates")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.mode == "async" and (args.max_lag if args.max_lag is not None else pins.RL["max_lag"]) < 1:
        p.error("async needs --max-lag 1 or more")
    Driver(args).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
