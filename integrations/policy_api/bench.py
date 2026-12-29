# SPDX-License-Identifier: Apache-2.0
"""Serving experiments: latency, replica scaling, replica crash, network delay with fallback, overload.

    python -m integrations.policy_api.bench --adapter RUN/lora/seed0 --run RUN/bench --gpu-csv RUN/gpu.csv \
        --stages latency,scale,kill,netem,overload --out integrations/policy_api/results/serving.json

Needs a running Ray cluster on this node (`ray start --head`). Each stage deploys the application it needs
with serve.py, drives it with client.py, and stores the raw answer records under --run. The results file
holds the summaries; every stage records its wall-clock window, so the GPU samples of that window are in it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import threading
import time
import urllib.request

from integrations.policy_api import analysis, client, pins, serve


class Ctx:
    def __init__(self, args):
        self.a = args
        self.run = pathlib.Path(args.run)
        self.run.mkdir(parents=True, exist_ok=True)
        self.cache = self.run / "frames.pkl"
        self.base = f"http://127.0.0.1:{args.port}"
        self.tb = None
        self.res: dict = {"job": os.environ.get("POLICY_API_JOB"), "settings": {k: v for k, v in vars(args).items()},
                          "host": {"gpus": os.environ.get("CUDA_VISIBLE_DEVICES"), "note": args.host_note}}
        old = pathlib.Path(args.out)
        if args.keep and old.exists():
            # A rerun of some stages keeps the other stages of the results file, with the job of each stage.
            prev = json.loads(old.read_text())
            runs = prev.get("runs", [{"job": prev.get("job"), "stages": [k for k in STAGES if k in prev],
                                      "settings": prev.get("settings"), "host": prev.get("host")}])
            self.res = {**{k: v for k, v in prev.items() if k in STAGES or k == "stage_seconds"},
                        **self.res, "runs": runs + [{"job": self.res["job"], "stages": args.stages.split(","),
                                                     "settings": self.res["settings"], "host": self.res["host"]}]}

    def deploy(self, app: str, replicas: int, size=pins.STUDENT_SIZE, max_age_s=None, max_queued=-1) -> float:
        return serve.deploy(app, replicas, "student", self.a.adapter, size, self.a.gpu_mem, self.a.max_ongoing,
                            max_queued, max_age_s, self.a.port)

    def drive(self, name: str, streams: int, policy: str, duration: float, rtt_s=0.0, jitter_s=0.0,
              local: bool = False, t_start: float | None = None) -> tuple[dict, list, list]:
        out = self.run / name
        urls = {"remote": f"{self.base}/remote/infer"}
        if local:
            urls["local"] = f"{self.base}/local/infer"
        cfg = client.run(urls, streams, self.a.rate, duration, policy, out, self.cache, rtt_s, jitter_s,
                         workers=min(self.a.client_workers, streams), seed=pins.SEED, t_start=t_start)
        recs, st = client.load_records(out)
        return cfg, recs, st

    def gpu(self, t0, t1):
        """GPU utilization and memory (nvidia-smi) and the vLLM KV-cache and queue gauges of the window."""
        out = {"nvidia_smi": analysis.gpu_window(self.a.gpu_csv, t0, t1) if self.a.gpu_csv else None,
               "vllm": analysis.metrics_window(self.run / "ray_metrics.jsonl", t0, t1)}
        return out

    def save(self):
        pathlib.Path(self.a.out).write_text(json.dumps(pins.public_path(self.res), indent=1))


def auth_headers() -> dict:
    """The metrics port of a Ray cluster with token authentication answers only with the cluster's token."""
    path = os.environ.get("RAY_AUTH_TOKEN_PATH")
    if not path or not os.path.exists(path):
        return {}
    return {"Authorization": "Bearer " + pathlib.Path(path).read_text().strip()}


class MetricsScraper(threading.Thread):
    """Every `period` s: the Prometheus text of the Ray metrics agent, filtered to Serve and vLLM lines."""

    def __init__(self, url: str, path: pathlib.Path, period: float = 2.0):
        super().__init__(daemon=True)
        self.url, self.path, self.period, self.stop = url, path, period, threading.Event()
        self.headers = auth_headers()

    def run(self):
        with open(self.path, "a") as f:
            while not self.stop.is_set():
                try:
                    req = urllib.request.Request(self.url, headers=self.headers)
                    text = urllib.request.urlopen(req, timeout=5).read().decode()
                    keep = [ln for ln in text.splitlines()
                            if not ln.startswith("#") and ("vllm" in ln or ln.startswith("ray_serve_"))]
                    f.write(json.dumps({"t": time.time(), "lines": keep}) + "\n")
                    f.flush()
                except Exception as e:  # noqa: BLE001
                    f.write(json.dumps({"t": time.time(), "error": str(e)}) + "\n")
                self.stop.wait(self.period)


def stage_latency(c: Ctx):
    """One replica, one stream: the latency without load, and the cold start of a replica."""
    ready = c.deploy("remote", 1)
    t0 = time.time()
    cfg, recs, st = c.drive("latency", 1, "fresh", c.a.level_s * 2)
    s = analysis.run_summary(recs, st, cfg["duration_s"])
    c.res["latency"] = {"replicas": 1, "streams": 1, "cold_start_s": ready, "summary": s,
                        "window": [t0, time.time()], "gpu": c.gpu(t0, time.time())}


def stage_scale(c: Ctx):
    """1, 2, 4 replicas: raise the number of streams until the level is no longer real time."""
    out = {}
    deadline_ms = c.a.deadline_s * 1e3
    for reps in c.a.replicas:
        ready = c.deploy("remote", reps)
        levels, best = [], 0
        for n in c.a.stream_levels:
            n = int(n * reps)
            t0 = time.time()
            cfg, recs, st = c.drive(f"scale_r{reps}_s{n}", n, "fresh", c.a.level_s)
            s = analysis.run_summary(recs, st, cfg["duration_s"])
            rt = analysis.realtime_ok(s, deadline_ms)
            g = c.gpu(t0, time.time())
            levels.append({"streams": n, "realtime": rt, "summary": s, "window": [t0, time.time()], "gpu": g})
            if c.tb is not None:
                tag = f"scale/replicas_{reps}"
                c.tb.add_scalar(f"{tag}/p95_latency_ms", s["latency_ms"].get("p95_ms", float("nan")), n)
                c.tb.add_scalar(f"{tag}/answers_per_s", s["answers_per_s"], n)
                for name, v in g["vllm"].items():
                    c.tb.add_scalar(f"{tag}/{name}_max_replica", v["max_replica"], n)
                if g["nvidia_smi"]:
                    # The GPUs that hold an engine: more than 30 % of the memory in use.
                    used = ([d for d in g["nvidia_smi"].values() if d["mem_frac_max"] > 0.3]
                            or [{"util_mean": 0.0, "mem_frac_max": 0.0}])
                    c.tb.add_scalar(f"{tag}/gpu_util_mean", sum(d["util_mean"] for d in used) / len(used), n)
                    c.tb.add_scalar(f"{tag}/gpu_mem_frac_max", max(d["mem_frac_max"] for d in used), n)
            print(f"[bench] scale r{reps} s{n}: {s['answers_per_s']:.1f}/s p95 {s['latency_ms'].get('p95_ms')} "
                  f"share {s['answered_share']:.3f} realtime {rt}", flush=True)
            if rt:
                best = max(best, n)
            elif len(levels) >= 2 and not levels[-2]["realtime"]:
                break
        peak = max(lv["summary"]["answers_per_s"] for lv in levels)
        out[str(reps)] = {"ready_s": ready, "levels": levels, "max_realtime_streams": best,
                          "peak_answers_per_s": peak, "peak_answers_per_s_per_gpu": peak / reps}
        c.res["scale"] = out
        c.save()


def capacity_streams(c: Ctx, reps: int) -> int:
    sc = c.res.get("scale", {}).get(str(reps))
    if sc and sc["max_realtime_streams"]:
        return sc["max_realtime_streams"]
    return c.a.fallback_streams * reps


def stage_kill(c: Ctx):
    """4 replicas, half the real-time capacity: SIGKILL one replica (and its engine process) mid-stream."""
    reps = max(c.a.replicas)
    c.deploy("remote", reps)
    n = max(1, capacity_streams(c, reps) // 2)
    states, stop = [], threading.Event()

    def poll():
        while not stop.is_set():
            states.append((time.time(), serve.replica_states("remote").get("RUNNING", 0)))
            time.sleep(0.25)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    killed = {}

    t_start = time.time() + 10.0

    def killer():
        time.sleep(max(0.0, t_start + c.a.kill_at_s - time.time()))
        pid = serve.replica_pids("remote")[0]
        killed["t"] = time.time()
        killed["pids"] = serve.kill_tree(pid)

    tk = threading.Thread(target=killer, daemon=True)
    tk.start()
    t0 = time.time()
    cfg, recs, st = c.drive("kill", n, "fresh", c.a.kill_run_s, t_start=t_start)
    tk.join()
    # Wait for the replacement replica if it is not back yet.
    deadline = time.time() + 900
    while serve.replica_states("remote").get("RUNNING", 0) < reps and time.time() < deadline:
        time.sleep(0.5)
    stop.set()
    th.join()
    tk_ = killed["t"]
    below = [t for t, k in states if t >= tk_ and k < reps]
    back = [t for t, k in states if t >= tk_ and k >= reps and below and t > below[0]]
    t_start = cfg["t_start"]
    tl = analysis.timeline(recs, t_start, t_start + cfg["duration_s"] + 5)
    after = [r for r in recs if r["capture_ts"] >= tk_]
    before = [r for r in recs if r["capture_ts"] < tk_]
    failed_after = [r for r in after if r["status"] not in ("ok", "stale")]
    s = analysis.run_summary(recs, st, cfg["duration_s"])
    lat_after = [(r["recv_ts"] - r["capture_ts"]) * 1e3 for r in after if r["status"] == "ok"]
    c.res["kill"] = {
        "replicas": reps, "streams": n, "kill_at_s": tk_ - t_start, "killed_pids": len(killed["pids"]),
        "detected_s": (below[0] - tk_) if below else None,
        "replica_back_s": (back[0] - tk_) if back else None,
        "failed_requests_after_kill": len(failed_after),
        "failed_status_counts": {k: sum(r["status"] == k for r in failed_after) for k in
                                 sorted({r["status"] for r in failed_after})},
        "answers_before": sum(r["status"] == "ok" for r in before),
        "answers_after": sum(r["status"] == "ok" for r in after),
        "max_latency_after_kill_ms": max(lat_after) if lat_after else None,
        "summary": s, "timeline": tl, "replica_states": states,
        "window": [t0, time.time()], "gpu": c.gpu(t0, time.time())}


def stage_netem(c: Ctx):
    """Emulated round-trip time to 3 remote replicas, with and without a local fallback replica."""
    reps = max(c.a.replicas)
    c.deploy("remote", reps - 1)
    c.deploy("local", 1, size=tuple(c.a.local_size))
    n = c.a.netem_streams
    out = []
    for rtt in c.a.rtt_ms:
        jit = rtt * c.a.jitter_frac / 1e3
        t0 = time.time()
        cfg, recs, st = c.drive(f"netem_{rtt}", n, "fresh", c.a.netem_s, rtt / 1e3, jit, local=True)
        ts = cfg["t_start"]
        te = ts + cfg["duration_s"]
        row = {"rtt_ms": rtt, "jitter_ms": jit * 1e3, "streams": n,
               "remote": analysis.run_summary(recs, st, cfg["duration_s"], "remote"),
               "local": analysis.run_summary(recs, st, cfg["duration_s"], "local"),
               "age_remote_only": analysis.decision_ages(recs, c.a.rate, ts + 2, te, c.a.deadline_s, False),
               "age_with_fallback": analysis.decision_ages(recs, c.a.rate, ts + 2, te, c.a.deadline_s, True),
               "window": [t0, time.time()], "gpu": c.gpu(t0, time.time())}
        out.append(row)
        print(f"[bench] netem {rtt} ms: remote p95 {row['remote']['latency_ms'].get('p95_ms')} age p95 "
              f"{row['age_remote_only']['age_ms'].get('p95_ms')} -> {row['age_with_fallback']['age_ms'].get('p95_ms')}",
              flush=True)
        c.res["netem"] = {"local_size": list(c.a.local_size), "remote_replicas": reps - 1, "rows": out}
        c.save()
    from ray import serve as rs
    rs.delete("local")


def stage_overload(c: Ctx):
    """Twice the real-time capacity on all replicas: a first-in first-out queue against freshness-first."""
    reps = max(c.a.replicas)
    n = 2 * capacity_streams(c, reps)
    out = {}
    for policy in ("fresh", "queue"):
        max_age = c.a.deadline_s if policy == "fresh" else None
        c.deploy("remote", reps, max_age_s=max_age)
        t0 = time.time()
        cfg, recs, st = c.drive(f"overload_{policy}", n, policy, c.a.overload_s)
        ts = cfg["t_start"]
        s = analysis.run_summary(recs, st, cfg["duration_s"])
        out[policy] = {"streams": n, "server_max_age_s": max_age, "summary": s,
                       "age": analysis.decision_ages(recs, c.a.rate, ts + 2, ts + cfg["duration_s"],
                                                     c.a.deadline_s, False),
                       "timeline": analysis.timeline(recs, ts, ts + cfg["duration_s"] + c.a.timeout_s),
                       "window": [t0, time.time()], "gpu": c.gpu(t0, time.time())}
        c.res["overload"] = out
        c.save()


STAGES = {"latency": stage_latency, "scale": stage_scale, "kill": stage_kill, "netem": stage_netem,
          "overload": stage_overload}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adapter")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-csv")
    ap.add_argument("--stages", default="latency,scale,kill,netem,overload")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--metrics-port", type=int, default=8090)
    ap.add_argument("--rate", type=float, default=2.0, help="clips per second for each stream")
    ap.add_argument("--deadline-s", type=float, default=0.5, help="real-time deadline from capture to answer")
    ap.add_argument("--gpu-mem", type=float, default=0.95)
    ap.add_argument("--max-ongoing", type=int, default=256)
    ap.add_argument("--replicas", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--stream-levels", type=float, nargs="+", default=[2, 4, 6, 8, 16, 32, 64, 128],
                    help="streams for each replica; the sweep stops after two levels that miss real time")
    ap.add_argument("--level-s", type=float, default=30.0)
    ap.add_argument("--fallback-streams", type=int, default=16)
    ap.add_argument("--kill-at-s", type=float, default=30.0)
    ap.add_argument("--kill-run-s", type=float, default=150.0)
    ap.add_argument("--netem-streams", type=int, default=16)
    ap.add_argument("--netem-s", type=float, default=45.0)
    ap.add_argument("--rtt-ms", type=float, nargs="+", default=[0, 50, 150, 300])
    ap.add_argument("--jitter-frac", type=float, default=0.2)
    ap.add_argument("--local-size", type=int, nargs=2, default=[320, 180])
    ap.add_argument("--overload-s", type=float, default=60.0)
    ap.add_argument("--timeout-s", type=float, default=30.0)
    ap.add_argument("--client-workers", type=int, default=16)
    ap.add_argument("--host-note", default="", help="where the run ran and what else ran on the node")
    ap.add_argument("--keep", action="store_true", help="keep the other stages of an existing results file")
    args = ap.parse_args()
    import ray

    ray.init(address="auto", namespace="policy_api", log_to_driver=False)
    c = Ctx(args)
    try:
        from integrations.policy_api import tb
        c.tb = tb.writer("bench", c.run, {k: v for k, v in vars(args).items()})
    except ImportError:          # tensorboard is not installed: the results file holds the same numbers
        c.tb = None
    client.build_cache(client.load_sources(None), pins.STUDENT_SIZE, c.cache)
    scr = MetricsScraper(f"http://127.0.0.1:{args.metrics_port}/metrics", c.run / "ray_metrics.jsonl")
    scr.start()
    for name in args.stages.split(","):
        t0 = time.time()
        print(f"[bench] stage {name}", flush=True)
        STAGES[name](c)
        c.res.setdefault("stage_seconds", {})[name] = time.time() - t0
        c.save()
    scr.stop.set()
    if c.tb is not None:
        c.tb.close()
    print(f"[bench] done: {args.out}")


if __name__ == "__main__":
    main()
