"""Prometheus metrics of a run (ours): one registry in the driver, one text endpoint on 127.0.0.1.

The driver collects the numbers of all actors (episodes, inference statistics, learner statistics) and sets
these metrics. `scrape()` reads the endpoint over HTTP, as a Prometheus server would; the run saves the text.
"""

from __future__ import annotations

import urllib.request

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, start_http_server

LATENCY_BUCKETS = (0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1.0)
BATCH_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
STALENESS_BUCKETS = (0, 1, 2, 3, 4, 8)


class Metrics:
    def __init__(self, port: int = 0, labels: dict | None = None):
        self.labels = dict(labels or {})
        names = list(self.labels)
        r = self.registry = CollectorRegistry()
        self.env_steps = Counter("rl_env_steps", "Environment steps of finished episodes", names, registry=r)
        self.episodes = Counter("rl_episodes", "Finished episodes", names, registry=r)
        self.steps_per_s = Gauge("rl_env_steps_per_second", "Env steps per second over the last iteration", names,
                                 registry=r)
        self.latency = Histogram("rl_inference_latency_seconds", "Server time of one request: queue and GPU",
                                 names, buckets=LATENCY_BUCKETS, registry=r)
        self.batch = Histogram("rl_inference_batch_size", "Requests in one GPU call", names, buckets=BATCH_BUCKETS,
                               registry=r)
        self.staleness = Histogram("rl_policy_staleness", "Learner version minus behavior version, per sample",
                                   names, buckets=STALENESS_BUCKETS, registry=r)
        self.reward = Gauge("rl_reward", "Mean reward component of the last batch", names + ["component"], registry=r)
        self.success = Gauge("rl_success_rate", "Success rate of the last batch (training instructions)", names,
                             registry=r)
        self.version = Gauge("rl_learner_version", "Weight version of the learner", names, registry=r)
        self.restarts = Counter("rl_env_actor_restarts", "Env actors that died and came back", names, registry=r)
        self.update_s = Gauge("rl_learner_update_seconds", "Seconds of the last learner update", names, registry=r)
        self.port = None
        if port is not None:
            server, _ = start_http_server(port, addr="127.0.0.1", registry=r)
            self.port = server.server_port

    def _l(self, metric, **extra):
        return metric.labels(**self.labels, **extra) if (self.labels or extra) else metric

    def episode(self, steps: int) -> None:
        self._l(self.env_steps).inc(steps)
        self._l(self.episodes).inc()

    def inference(self, stats: dict) -> None:
        for v in stats.get("latency", []):
            self._l(self.latency).observe(v)
        for v in stats.get("batch_sizes", []):
            self._l(self.batch).observe(v)

    def iteration(self, row: dict) -> None:
        self._l(self.steps_per_s).set(row["env_steps_per_second"])
        for k, v in row["reward_means"].items():
            self._l(self.reward, component=k).set(v)
        self._l(self.success).set(row["success_rate"])
        self._l(self.version).set(row["learner"]["version"])
        self._l(self.update_s).set(row["learner"]["seconds"])
        for s, c in row["learner"]["staleness"].items():
            for _ in range(int(c)):                     # one observation for each sample (env step)
                self._l(self.staleness).observe(int(s))

    def restart(self) -> None:
        self._l(self.restarts).inc()

    def scrape(self) -> str:
        if self.port is None:
            from prometheus_client import generate_latest
            return generate_latest(self.registry).decode()
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/metrics", timeout=10) as resp:
            return resp.read().decode()
