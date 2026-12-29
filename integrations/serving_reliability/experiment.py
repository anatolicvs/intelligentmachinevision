"""Runs the measurement stages against supervised servers and writes one results file.

Stages (each one can fail alone; the file then names it under "not_run"):
  startup    cold start of one replica: process start to "ready"
  parity     the server answers equal the reference forward pass (policy), or have the right shape (openpi)
  sweep      closed-loop load at several client counts: latency percentiles and throughput
  fault      one replica, paced clients; SIGKILL (crash) and SIGSTOP (hang) to our own server process
  scale      one replica for each GPU (or CPU replicas): throughput against the number of replicas
  failover   two or more replicas, paced clients with failover; SIGKILL one replica

All times in the file are seconds after the start of the monitor, so the GPU series,
the supervisor events and the requests share one clock.

  python -m integrations.serving_reliability.experiment --profile policy --backend torch --device cuda \
      --weights "$IMV_DATA/serving_reliability/so101_vision_actor.npz" --out results/policy_gpu.json
"""

import argparse
import datetime
import json
import os
import pathlib
import platform
import signal
import sys
import threading
import time

import numpy as np

from . import loadgen, monitor, policy_net, stats, supervisor

SCHEMA = "serving_reliability/1"
REPO = pathlib.Path(__file__).resolve().parents[2]
LOST = ("exit_detected", "hang_detected", "exit_during_start", "start_timeout")

PROFILES = {
    "policy": {
        "levels": (1, 2, 4, 8, 16, 32, 64, 128), "modes": (("no_batching", 1), ("dynamic_batching", 64)),
        "level_s": 6.0, "warmup_s": 1.0, "deadline_s": 1.0, "attempt_timeout_s": 0.25, "backoff_s": 0.02,
        "fault": {"clients": 8, "hz": 50.0, "duration_s": 40.0, "kill_s": 10.0, "hang_s": 25.0},
        "scale": {"clients_per_replica": 32, "duration_s": 8.0},
        "failover": {"clients": 8, "hz": 50.0, "duration_s": 24.0, "kill_s": 8.0},
        "start_timeout_s": 120.0, "probe_interval_s": 0.1, "probe_timeout_s": 0.25, "serve_batch": 64,
    },
    "vla": {
        "levels": (1, 2, 4), "modes": (("no_batching", 1),),
        "level_s": 30.0, "warmup_s": 3.0, "deadline_s": 20.0, "attempt_timeout_s": 10.0, "backoff_s": 0.2,
        "fault": None,
        "scale": {"clients_per_replica": 2, "duration_s": 30.0},
        "failover": {"clients": 4, "hz": 2.0, "duration_s": None, "kill_s": 10.0},
        "start_timeout_s": 1500.0, "probe_interval_s": 0.5, "probe_timeout_s": 2.0, "serve_batch": 1,
    },
}
QUICK = {"levels": (1, 4), "level_s": 2.0, "warmup_s": 0.5,
         "fault": {"clients": 4, "hz": 50.0, "duration_s": 14.0, "kill_s": 3.0, "hang_s": 8.0},
         "scale": {"clients_per_replica": 4, "duration_s": 2.5},
         "failover": {"clients": 4, "hz": 50.0, "duration_s": 9.0, "kill_s": 3.0}}


def clean(value):
    """NumPy types to plain Python, floats to 6 significant digits. Keeps the JSON small and stable."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if value != value else float(f"{float(value):.6g}")
    return value


def public_path(path):
    """A path with the data folder written as $IMV_DATA. Results must not hold site paths."""
    if not path:
        return path
    text = str(path)
    data = os.environ.get("IMV_DATA")
    for root in filter(None, (data, os.path.realpath(data) if data else None)):
        if text.startswith(root):
            return "$IMV_DATA" + text[len(root):]
    return os.path.basename(text)


def cpu_model():
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


class Fleet:
    """The supervised replicas of one stage."""

    def __init__(self, args, profile, events, gpus):
        self.args, self.profile, self.events, self.gpus = args, profile, events, gpus
        self.replicas = []
        self.generation = 0

    def command(self, index, port, max_batch):
        a = self.args
        command = [sys.executable, "-m", "integrations.serving_reliability.server", "--backend", a.backend,
                   "--port", str(port), "--replica", str(index), "--max-batch", str(max_batch),
                   "--max-wait-ms", str(a.max_wait_ms)]
        if a.backend == "openpi":
            command += ["--config", a.config, "--checkpoint", a.checkpoint]
        else:
            command += ["--device", a.device, "--threads", str(a.threads)]
            if a.weights:
                command += ["--weights", a.weights]
        return command

    def start(self, count, max_batch):
        """Stops the old replicas, starts `count` new ones, waits until all are ready. Returns the start times."""
        self.stop()
        self.generation += 1
        rules = supervisor.Rules(start_timeout_s=self.profile["start_timeout_s"])
        t_begin = time.time()
        for index in range(count):
            env = dict(os.environ)
            if self.gpus and self.args.device == "cuda":
                env["CUDA_VISIBLE_DEVICES"] = str(self.gpus[index % len(self.gpus)]["index"])
            log = os.path.join(self.args.log_dir, f"server_g{self.generation}_r{index}.log")
            port = supervisor.free_port()
            replica = supervisor.Replica(index, self.command(index, port, max_batch), port, self.events, env=env,
                                         log_path=log, rules=rules, cwd=str(REPO),
                                         probe_interval_s=self.profile["probe_interval_s"],
                                         probe_timeout_s=self.profile["probe_timeout_s"])
            replica.start()
            self.replicas.append(replica)
        ready = []
        for replica in self.replicas:
            if not replica.wait_ready(self.profile["start_timeout_s"]):
                raise RuntimeError(f"replica {replica.index} did not get ready; see {os.path.basename(replica.log_path)}")
            done = [e["t"] for e in self.events if e["replica"] == replica.index and e["kind"] == "ready"
                    and e["t"] >= t_begin]
            ready.append(done[0] - t_begin)
        return ready

    def endpoints(self):
        return [("127.0.0.1", replica.port) for replica in self.replicas]

    def stop(self):
        for replica in self.replicas:
            replica.stop()
        self.replicas = []


def level_summary(result, warmup_s, mon):
    """Statistics of one load level, without the warm-up part."""
    rec = result["records"]
    keep = rec["t_s"] >= warmup_s
    ok = keep & (rec["ok"] > 0)
    duration = result["config"]["duration_s"] - warmup_s
    out = stats.summarize(rec["latency_ms"][ok], duration, failed=int((keep & (rec["ok"] == 0)).sum()))
    out["clients"] = result["config"]["clients"]
    out["load_processes"] = result["processes"]
    out["failed_attempts"] = len([f for f in result["failed_attempts"] if f["t_s"] >= warmup_s])
    if ok.any():
        out["batch_mean"] = float(rec["batch"][ok].mean())
        out["batch_max"] = int(rec["batch"][ok].max())
        out["server_queue_ms_mean"] = float(rec["queue_us"][ok].mean() / 1e3)
        out["server_infer_ms_mean"] = float(rec["infer_us"][ok].mean() / 1e3)
        out["quantiles_ms"] = stats.quantile_curve(rec["latency_ms"][ok])
        counts = np.bincount(rec["endpoint"][ok].astype(int))
        out["served_by_replica"] = counts.tolist()
    t0 = result["t_start"]
    out["gpu_mean"] = mon.gpu_mean(t0 + warmup_s, t0 + result["config"]["duration_s"])
    out["server_cpu_pct"] = mon.cpu_mean(t0 + warmup_s, t0 + result["config"]["duration_s"])
    return out


def analyze_injection(inject, events, result, settle_s=0.5):
    """What one fault did: the supervisor's view (events) and the clients' view (requests)."""
    t_run = result["t_start"]
    later = [e for e in events if e["replica"] == inject["replica"] and e["t"] >= inject["t"]]
    detect = next((e for e in later if e["kind"] in LOST), None)
    spawn = next((e for e in later if detect and e["kind"] == "spawn" and e["t"] >= detect["t"]), None)
    ready = next((e for e in later if spawn and e["kind"] == "ready" and e["t"] >= spawn["t"]), None)
    out = {"signal": inject["kind"].replace("inject_", ""), "replica": inject["replica"],
           "t_inject_s": inject["t"] - t_run, "detected_as": detect["kind"] if detect else None}
    if detect:
        out["detect_ms"] = (detect["t"] - inject["t"]) * 1e3
    if spawn:
        out["respawn_ms"] = (spawn["t"] - detect["t"]) * 1e3
    if ready:
        out["start_to_ready_ms"] = (ready["t"] - spawn["t"]) * 1e3
        out["inject_to_ready_ms"] = (ready["t"] - inject["t"]) * 1e3
    rec = result["records"]
    t_a = out["t_inject_s"]
    t_b = (ready["t"] - t_run + settle_s) if ready else result["config"]["duration_s"]
    window = (rec["t_s"] + rec["latency_ms"] / 1e3 >= t_a) & (rec["t_s"] < t_b)
    good = rec["ok"] > 0
    out["window_s"] = [t_a, t_b]
    out["requests_in_window"] = int(window.sum())
    out["failed_requests"] = int((window & ~good).sum())
    out["requests_ok_after_retry"] = int((window & good & (rec["attempts"] > 1)).sum())
    out["failed_attempts"] = len([f for f in result["failed_attempts"] if t_a <= f["t_s"] < t_b])
    kinds = {}
    for f in result["failed_attempts"]:
        if t_a <= f["t_s"] < t_b:
            kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
    out["failed_attempt_kinds"] = kinds
    if (window & good).any():
        out["max_latency_ms_in_window"] = float(rec["latency_ms"][window & good].max())
    done = rec["t_s"] + rec["latency_ms"] / 1e3
    gaps = []
    recovered = 0
    clients = sorted(set(rec["client"].astype(int).tolist()))
    for c in clients:
        mine = (rec["client"] == c) & good
        gap, _ = stats.longest_gap(done[mine].tolist(), max(t_a - 1.0, 0.0), min(t_b + 1.0, result["config"]["duration_s"]))
        gaps.append(gap * 1e3)
        if (mine & (rec["t_s"] >= t_b - settle_s)).any():
            recovered += 1
    out["clients"] = len(clients)
    out["clients_recovered"] = recovered
    out["no_answer_gap_ms_max"] = max(gaps) if gaps else None
    out["no_answer_gap_ms_median"] = float(np.median(gaps)) if gaps else None
    return out


def compact_requests(result):
    rec = result["records"]
    return {"t_ms": np.round(rec["t_s"] * 1e3).astype(int).tolist(),
            "latency_us": np.round(rec["latency_ms"] * 1e3).astype(int).tolist(),
            "ok": rec["ok"].astype(int).tolist(), "attempts": rec["attempts"].astype(int).tolist(),
            "endpoint": rec["endpoint"].astype(int).tolist(), "client": rec["client"].astype(int).tolist(),
            "failed_attempts": result["failed_attempts"]}


def paced_stage(fleet, bodies, spec, profile, mon, injections, failover, lead_s):
    """Paced load with scheduled signals. injections: list of (seconds after start, replica index, signal)."""
    t_start, collect = loadgen.start_load(
        fleet.endpoints(), bodies, clients=spec["clients"], duration_s=spec["duration_s"],
        processes=min(4, spec["clients"]), hz=spec["hz"], deadline_s=profile["deadline_s"],
        attempt_timeout_s=profile["attempt_timeout_s"], backoff_s=profile["backoff_s"], failover=failover,
        lead_s=lead_s)
    done = []

    def inject():
        for offset, index, sig in injections:
            time.sleep(max(0.0, t_start + offset - time.time()))
            try:
                done.append(fleet.replicas[index].inject(sig))
            except RuntimeError as error:
                print(f"[experiment] injection skipped: {error}", flush=True)

    thread = threading.Thread(target=inject, daemon=True)
    thread.start()
    result = collect()
    thread.join(timeout=5.0)
    time.sleep(1.0)  # let the last supervisor events arrive
    injected = [e for e in fleet.events if e["kind"].startswith("inject_") and e["t"] >= t_start]
    rec = result["records"]
    good = rec["ok"] > 0
    out = {"t_start_s": t_start - mon.t0, "clients": spec["clients"], "hz": spec["hz"],
           "duration_s": spec["duration_s"], "deadline_ms": profile["deadline_s"] * 1e3,
           "attempt_timeout_ms": profile["attempt_timeout_s"] * 1e3, "backoff_ms": profile["backoff_s"] * 1e3,
           "failover": failover, "replicas": len(fleet.replicas),
           "requests": int(len(good)), "requests_ok": int(good.sum()), "requests_failed": int((~good).sum()),
           "skipped_ticks": result["skipped_ticks"], "failed_attempts": len(result["failed_attempts"]),
           "latency_ok": stats.summarize(rec["latency_ms"][good], spec["duration_s"]),
           "injections": [analyze_injection(e, fleet.events, result) for e in injected],
           "timeline": stats.timeline(rec["t_s"].tolist(), good.tolist(), rec["latency_ms"].tolist(), 0.1,
                                      spec["duration_s"]),
           "served_by_replica": np.bincount(rec["endpoint"][good].astype(int), minlength=len(fleet.replicas)).tolist(),
           "gpu_mean": mon.gpu_mean(t_start, t_start + spec["duration_s"])}
    return out, compact_requests(result)


def make_bodies(args):
    if args.backend == "openpi":
        from .backends import encode_openpi_observation

        rng = np.random.default_rng(3)
        return [encode_openpi_observation(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
                                          rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
                                          rng.normal(size=8).astype(np.float32), "put the bowl on the plate")
                for _ in range(4)], None, None
    weights = policy_net.load_weights(args.weights) if args.weights else policy_net.random_weights(args.seed)
    obs = policy_net.sample_observations(weights, 256, seed=7)
    return [row.tobytes() for row in obs], weights, obs


def main():
    parser = argparse.ArgumentParser(description="Serving measurements: latency, throughput, faults, scale.")
    parser.add_argument("--profile", default="policy", choices=sorted(PROFILES))
    parser.add_argument("--backend", default="numpy", choices=("numpy", "torch", "openpi"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads of one torch replica")
    parser.add_argument("--weights")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", default="pi05_libero")
    parser.add_argument("--checkpoint")
    parser.add_argument("--max-wait-ms", type=float, default=0.0)
    parser.add_argument("--replicas", default="1,2,4", help="replica counts of the scale stage")
    parser.add_argument("--load-processes", type=int, default=8, help="client processes for one replica")
    parser.add_argument("--stages", default="startup,parity,sweep,fault,scale,failover")
    parser.add_argument("--label", default=None, help="name of the run in the results file")
    parser.add_argument("--out", required=True)
    parser.add_argument("--log-dir", default="logs/serving_reliability")
    parser.add_argument("--quick", action="store_true", help="short stages, for a smoke test")
    args = parser.parse_args()

    profile = dict(PROFILES[args.profile])
    if args.quick:
        profile.update({k: v for k, v in QUICK.items() if profile.get(k) is not None})
    stages = [s for s in args.stages.split(",") if s]
    os.makedirs(args.log_dir, exist_ok=True)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wall0 = time.time()

    gpus = monitor.gpu_inventory() if args.device == "cuda" or args.backend == "openpi" else []
    if args.backend == "openpi":
        args.device = "cuda"
    bodies, weights, observations = make_bodies(args)
    events = []
    fleet = Fleet(args, profile, events, gpus)
    mon = monitor.Monitor(replicas=lambda: list(fleet.replicas)).start()
    serve_batch = profile["serve_batch"]
    lead_s = 3.0
    result = {
        "schema": SCHEMA, "run": args.label or f"{args.profile}_{args.device}",
        "meta": {"host": os.environ.get("IMV_NODE_ALIAS", "node-unknown"), "slurm_job": os.environ.get("SLURM_JOB_ID"),
                 "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(),
                 "numpy": np.__version__, "cpu": cpu_model(), "cpus_allocated": len(os.sched_getaffinity(0)),
                 "gpus": gpus, "device": args.device, "quick": args.quick},
        "model": {"backend": args.backend, "weights": public_path(args.weights),
                  "config": args.config if args.backend == "openpi" else None,
                  "request_bytes": len(bodies[0])},
        "settings": {k: v for k, v in profile.items() if k not in ("fault", "scale", "failover")},
        "not_run": [],
    }
    result["settings"]["max_wait_ms"] = args.max_wait_ms
    result["settings"]["supervisor"] = {"tick_ms": 20, **{k: v for k, v in vars(supervisor.Rules(
        start_timeout_s=profile["start_timeout_s"])).items()}}

    def save():
        result["meta"]["wall_seconds"] = round(time.time() - wall0, 1)
        result["events"] = [{"t_s": e["t"] - mon.t0, "replica": e["replica"], "kind": e["kind"]} for e in events]
        result["monitor"] = mon.series()
        with open(out_path, "w") as handle:
            json.dump(clean(result), handle, separators=(",", ":"))

    def stage(name, function):
        if name not in stages:
            return
        print(f"[experiment] stage {name}", flush=True)
        mon.mark(name)
        try:
            function()
        except Exception as error:
            print(f"[experiment] stage {name} failed: {error!r}", flush=True)
            result["not_run"].append({"stage": name, "reason": repr(error)[:300]})
        save()

    def do_startup():
        ready = fleet.start(1, serve_batch)
        _, info = loadgen.fetch(fleet.replicas[0].port, "/info")
        counters = monitor.scrape(fleet.replicas[0].port, timeout_s=2.0) or {}
        result["model"].update(json.loads(info))
        result["model"].pop("pid", None)
        result["startup"] = {"cold_start_to_ready_s": ready[0], "server_load_s": counters.get("sr_load_seconds"),
                             "gpu_after_load": mon.gpu_mean(time.time() - 1.5, time.time())}

    def do_parity():
        if not fleet.replicas:
            fleet.start(1, serve_batch)
        port = fleet.replicas[0].port
        if args.backend == "openpi":
            shapes, finite, times = [], True, []
            for body in bodies[:3]:
                t0 = time.perf_counter()
                status, payload = loadgen.fetch(port, "/act", timeout_s=60.0, body=body)
                times.append((time.perf_counter() - t0) * 1e3)
                actions = np.frombuffer(payload, dtype="<f4")
                shapes.append(len(actions))
                finite = finite and status == 200 and bool(np.isfinite(actions).all())
            _, info = loadgen.fetch(port, "/info")
            result["parity"] = {"kind": "shape", "requests": 3, "all_finite": finite, "values_per_answer": shapes,
                                "action_shape": json.loads(info).get("action_shape"), "latency_ms": times}
            return
        count = 64
        answers = []
        for body in bodies[:count]:
            status, payload = loadgen.fetch(port, "/act", body=body)
            if status != 200:
                raise RuntimeError(f"/act answered {status}")
            answers.append(np.frombuffer(payload, dtype="<f4"))
        reference = policy_net.forward(weights, observations[:count])
        status_bad, _ = loadgen.fetch(port, "/act", body=b"short")
        result["parity"] = {"kind": "values", "requests": count, "reference": "NumPy forward pass (policy_net.py)",
                            "max_abs_diff": float(np.abs(np.stack(answers) - reference).max()),
                            "action_abs_mean": float(np.abs(reference).mean()), "bad_body_status": status_bad}

    def do_sweep():
        result["sweep"] = []
        for label, max_batch in profile["modes"]:
            fleet.start(1, max_batch)
            loadgen.run_load(fleet.endpoints(), bodies, clients=2, duration_s=1.0, processes=2, lead_s=lead_s)
            for clients in profile["levels"]:
                load = loadgen.run_load(
                    fleet.endpoints(), bodies, clients=clients, duration_s=profile["level_s"],
                    processes=min(args.load_processes, clients), deadline_s=profile["deadline_s"],
                    attempt_timeout_s=profile["attempt_timeout_s"], backoff_s=profile["backoff_s"], lead_s=lead_s)
                row = level_summary(load, profile["warmup_s"], mon)
                row.update({"mode": label, "max_batch": max_batch, "t_start_s": load["t_start"] - mon.t0})
                result["sweep"].append(row)
                print(f"[experiment]   {label} clients={clients}: {row['throughput_rps']:.0f} req/s, "
                      f"p50 {row.get('p50_ms', float('nan')):.2f} ms, p99 {row.get('p99_ms', float('nan')):.2f} ms, "
                      f"failed {row['failed']}", flush=True)
                save()

    def do_fault():
        spec = profile["fault"]
        if spec is None:
            raise RuntimeError("this profile has no single-replica fault stage; see failover")
        fleet.start(1, serve_batch)
        injections = [(spec["kill_s"], 0, signal.SIGKILL), (spec["hang_s"], 0, signal.SIGSTOP)]
        result["fault"], requests = paced_stage(fleet, bodies, spec, profile, mon, injections, False, lead_s)
        with open(out_path.with_name(out_path.stem + "_fault_requests.json"), "w") as handle:
            json.dump(clean(requests), handle, separators=(",", ":"))
        for row in result["fault"]["injections"]:
            print(f"[experiment]   {row['signal']}: detected after {row.get('detect_ms', float('nan')):.0f} ms, "
                  f"ready after {row.get('inject_to_ready_ms', float('nan')):.0f} ms, "
                  f"failed requests {row['failed_requests']}, clients back {row['clients_recovered']}/{row['clients']}",
                  flush=True)

    def do_scale():
        spec = profile["scale"]
        limit = len(gpus) if gpus else max(1, len(os.sched_getaffinity(0)) // 4)
        counts = [int(c) for c in args.replicas.split(",") if int(c) <= limit] or [1]
        result["scale"] = []
        for count in counts:
            ready = fleet.start(count, serve_batch)
            clients = spec["clients_per_replica"] * count
            load = loadgen.run_load(
                fleet.endpoints(), bodies, clients=clients, duration_s=spec["duration_s"],
                processes=min(args.load_processes * count, clients, max(2, len(os.sched_getaffinity(0)) // 2)),
                deadline_s=profile["deadline_s"], attempt_timeout_s=profile["attempt_timeout_s"],
                backoff_s=profile["backoff_s"], lead_s=lead_s)
            row = level_summary(load, profile["warmup_s"], mon)
            row.pop("quantiles_ms", None)
            row.update({"replicas": count, "start_to_ready_s": ready, "t_start_s": load["t_start"] - mon.t0})
            result["scale"].append(row)
            print(f"[experiment]   replicas={count}: {row['throughput_rps']:.0f} req/s, "
                  f"p50 {row.get('p50_ms', float('nan')):.2f} ms", flush=True)
            save()

    def do_failover():
        spec = dict(profile["failover"])
        count = min(2, len(gpus)) if gpus else 2
        if count < 2:
            raise RuntimeError("failover needs two replicas; this run has one GPU")
        ready = fleet.start(count, serve_batch)
        if spec["duration_s"] is None:  # long enough for the restart of a large model
            spec["duration_s"] = round(spec["kill_s"] + 1.5 * max(ready) + 20.0, 1)
        injections = [(spec["kill_s"], 0, signal.SIGKILL)]
        result["failover"], requests = paced_stage(fleet, bodies, spec, profile, mon, injections, True, lead_s)
        result["failover"]["start_to_ready_s"] = ready
        with open(out_path.with_name(out_path.stem + "_failover_requests.json"), "w") as handle:
            json.dump(clean(requests), handle, separators=(",", ":"))
        for row in result["failover"]["injections"]:
            print(f"[experiment]   failover {row['signal']}: failed requests {row['failed_requests']}, "
                  f"failed attempts {row['failed_attempts']}, replica ready again after "
                  f"{row.get('inject_to_ready_ms', float('nan')):.0f} ms", flush=True)

    try:
        stage("startup", do_startup)
        stage("parity", do_parity)
        stage("sweep", do_sweep)
        stage("fault", do_fault)
        stage("scale", do_scale)
        stage("failover", do_failover)
    finally:
        fleet.stop()
        time.sleep(0.6)
        mon.stop()
        save()
    print(f"[experiment] wrote {out_path} after {result['meta']['wall_seconds']} s; not run: "
          f"{[r['stage'] for r in result['not_run']]}", flush=True)
    return 1 if result["not_run"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
