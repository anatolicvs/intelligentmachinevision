"""Fault tolerance of RLlib, measured (ours): kill env-runner processes during an APPO run, then restore a checkpoint.

Two commands, from the repository root, inside a running Ray cluster (slurms/rllib_scaling.sh starts one):
  python -m reinforcement_learning.rllib.fault kill    --out DIR [--env-runners 32 --kills 8 ...]
  python -m reinforcement_learning.rllib.fault restore --out DIR --checkpoint DIR/checkpoint --minutes 3

`kill`: a baseline phase, then SIGKILL of `--kills` env-runner processes (two times), then a recovery phase, then a
checkpoint. It writes metrics.jsonl (one row for each iteration, with the wall time), events.jsonl (each kill, with
the PIDs) and, with `--scrape-port`, the Prometheus text of Ray's metrics agent every `--scrape-every` seconds.
`restore`: a new driver process loads the checkpoint, checks the counters and the weights, and trains on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import signal
import threading
import time
import urllib.request

from . import train


def state_digest(state: dict, keys=None) -> str:
    """SHA-256 over sorted parameter names and float32 bytes. `keys`: only these names."""
    import numpy as np
    h = hashlib.sha256()
    for k in sorted(keys if keys is not None else state):
        h.update(k.encode())
        h.update(np.ascontiguousarray(np.asarray(state[k], np.float32)).tobytes())
    return h.hexdigest()


def checkpoint_module_state(checkpoint: str | pathlib.Path) -> dict:
    """The module parameters that the checkpoint stores for the learner (default module)."""
    import pickle
    path = pathlib.Path(checkpoint) / "learner_group" / "learner" / "rl_module" / "default_policy" / "module_state.pkl"
    with path.open("rb") as f:
        return pickle.load(f)


def learner_state(algo) -> dict:
    w = algo.learner_group.get_weights()
    return w.get("default_policy", w)


def auth_header() -> dict:
    """Ray 2.61 turns token authentication on by default. Prometheus scrapes send the cluster token as a Bearer
    token (install_and_start_prometheus.py:31-70 at ray-2.61.0): RAY_AUTH_TOKEN, else the file RAY_AUTH_TOKEN_PATH,
    else ~/.ray/auth_token. The token is never printed."""
    token = os.environ.get("RAY_AUTH_TOKEN", "").strip()
    if not token:
        path = pathlib.Path(os.environ.get("RAY_AUTH_TOKEN_PATH") or pathlib.Path.home() / ".ray" / "auth_token")
        token = path.read_text().strip() if path.is_file() else ""
    return {"Authorization": f"Bearer {token}"} if token else {}


class Scraper(threading.Thread):
    """Reads the Prometheus endpoint of Ray's metrics agent every `every` seconds and keeps each text."""

    def __init__(self, url: str, folder: pathlib.Path, every: float):
        super().__init__(daemon=True)
        self.url, self.folder, self.every = url, folder, every
        self.stop_event = threading.Event()
        self.count = 0
        folder.mkdir(parents=True, exist_ok=True)

    def run(self):
        while not self.stop_event.is_set():
            t = time.time()
            try:
                text = urllib.request.urlopen(urllib.request.Request(self.url, headers=auth_header()),
                                              timeout=5).read().decode()
                (self.folder / f"scrape_{int(t)}.prom").write_text(text)
                self.count += 1
            except OSError as e:
                print(f"[fault] scrape failed: {e}", flush=True)
            self.stop_event.wait(self.every)


def init_ray(address: str):
    """Joins the cluster at `address`; "local" starts a small local cluster (tests on a workstation)."""
    import ray
    env = {"env_vars": {"PYTHONPATH": str(pathlib.Path(__file__).resolve().parents[2]), "OMP_NUM_THREADS": "1"}}
    if address == "local":
        ray.init(num_cpus=8, include_dashboard=False, runtime_env=env)
    else:
        ray.init(address=address, runtime_env=env)


def env_runner_pids(algo) -> list[int]:
    return list(algo.env_runner_group.foreach_env_runner(lambda er: os.getpid(), local_env_runner=False))


def run_phase(algo, minutes: float, log, start: float, phase: str, gauges=None) -> dict:
    end = time.time() + 60 * minutes
    row = {}
    while time.time() < end:
        result = algo.train()
        row = {"iter": int(result.get("training_iteration", 0)), "wall_s": round(time.time() - start, 2),
               "phase": phase, **train.result_row(result)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        if gauges:
            gauges.update(row)
        print(f"[fault] {phase} it {row['iter']} wall {row['wall_s']:.0f}s sampled/s "
              f"{row.get('sampled_per_s', 0):.0f} healthy {row.get('healthy_env_runners')} "
              f"restarts {row.get('env_runner_restarts')}", flush=True)
    return row


def cmd_kill(args) -> int:
    import ray
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    init_ray(args.ray_address)
    targs = train.parse_args(["--algo", "APPO", "--env", args.env, "--out", str(out), "--env-runners",
                              str(args.env_runners), "--gpus-per-learner", str(args.gpus_per_learner),
                              "--eval-episodes", "0", "--seed", str(args.seed)])
    cfg = train.make_config(targs).fault_tolerance(
        restart_failed_env_runners=True, max_num_env_runner_restarts=1000,
        delay_between_env_runner_restarts_s=args.restart_delay_s, env_runner_health_probe_timeout_s=30.0)
    algo = cfg.build_algo()
    gauges = train.RayGauges("APPO_fault") if args.scrape_port else None
    scraper = None
    if args.scrape_port:
        scraper = Scraper(f"http://127.0.0.1:{args.scrape_port}/metrics", out / "scrapes", args.scrape_every)
        scraper.start()
    start = time.time()
    events = (out / "events.jsonl").open("w")
    with (out / "metrics.jsonl").open("w") as log:
        def phase(minutes, name):
            return run_phase(algo, minutes, log, start, name, gauges)

        last = phase(args.baseline_min, "baseline")
        for k in range(args.kill_rounds):
            pids = env_runner_pids(algo)
            victims = pids[: args.kills]
            for pid in victims:
                os.kill(pid, signal.SIGKILL)
            ev = {"wall_s": round(time.time() - start, 2), "round": k + 1, "killed_pids": victims,
                  "env_runners_before": len(pids), "signal": "SIGKILL"}
            events.write(json.dumps(ev) + "\n")
            events.flush()
            print(f"[fault] killed {len(victims)} of {len(pids)} env runners: {ev}", flush=True)
            last = phase(args.recover_min, f"after_kill_{k + 1}")
        t = time.time()
        algo.save_to_path(str(out / "checkpoint"))
        # The counters of the last iteration are the counters inside the checkpoint.
        saved = {"wall_s": round(time.time() - start, 2), "save_s": round(time.time() - t, 2),
                 "weights_sha256_on_disk": state_digest(checkpoint_module_state(out / "checkpoint")),
                 "counters": {k: last.get(k) for k in ("iter", "env_steps_sampled", "env_steps_trained", "episodes")}}
    meta = json.loads((out / "checkpoint" / "rllib_checkpoint.json").read_text())
    saved["checkpoint_meta"] = {k: meta.get(k) for k in ("type", "checkpoint_version", "ray_version")}
    events.write(json.dumps({"checkpoint": saved}) + "\n")
    events.close()
    if scraper:
        scraper.stop_event.set()
        scraper.join(timeout=10)
    (out / "kill_summary.json").write_text(json.dumps({"scrapes": scraper.count if scraper else 0, **saved},
                                                      indent=1) + "\n")
    algo.stop()
    ray.shutdown()
    return 0


def cmd_restore(args) -> int:
    import ray
    from ray.rllib.algorithms.algorithm import Algorithm
    out = pathlib.Path(args.out)
    init_ray(args.ray_address)
    t = time.time()
    algo = Algorithm.from_checkpoint(args.checkpoint)
    restore_s = time.time() - t
    disk = checkpoint_module_state(args.checkpoint)
    digest = state_digest(learner_state(algo), keys=sorted(disk))
    start = time.time()
    with (out / "restore_metrics.jsonl").open("w") as log:
        first = run_phase(algo, args.minutes, log, start, "restored")
    rows = [json.loads(line) for line in (out / "restore_metrics.jsonl").read_text().splitlines()]
    summary = {"restore_s": round(restore_s, 2), "weights_sha256_after_restore": digest,
               "weights_sha256_on_disk": state_digest(disk), "weights_equal": digest == state_digest(disk),
               "first_row": rows[0] if rows else None, "last_row": first}
    (out / "restore_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[fault] restore summary {json.dumps(summary)[:600]}", flush=True)
    algo.stop()
    ray.shutdown()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kill")
    k.add_argument("--out", required=True)
    k.add_argument("--env", default="HalfCheetah-v5")
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--env-runners", type=int, default=32)
    k.add_argument("--gpus-per-learner", type=float, default=1.0)
    k.add_argument("--kills", type=int, default=8)
    k.add_argument("--kill-rounds", type=int, default=2)
    k.add_argument("--baseline-min", type=float, default=4.0)
    k.add_argument("--recover-min", type=float, default=4.0)
    k.add_argument("--restart-delay-s", type=float, default=60.0, help="RLlib default: 60 s")
    k.add_argument("--scrape-port", type=int, default=0)
    k.add_argument("--scrape-every", type=float, default=10.0)
    k.add_argument("--ray-address", default="auto")
    r = sub.add_parser("restore")
    r.add_argument("--out", required=True)
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--minutes", type=float, default=3.0)
    r.add_argument("--ray-address", default="auto")
    args = p.parse_args(argv)
    return {"kill": cmd_kill, "restore": cmd_restore}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
