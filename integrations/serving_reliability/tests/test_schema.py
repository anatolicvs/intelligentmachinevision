"""The results schema: a good file passes, each kind of damage is found, and the real files pass."""

import copy
import json
import pathlib

import pytest

from integrations.serving_reliability import schema, stats

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"


def good_file():
    level = stats.summarize([1.0, 2.0, 3.0, 4.0], duration_s=2.0)
    level.update({"mode": "no_batching", "clients": 1, "quantiles_ms": stats.quantile_curve([1.0, 2.0, 3.0, 4.0])})
    paced = {"requests": 5, "requests_ok": 4, "requests_failed": 1, "skipped_ticks": 2, "clients": 2,
             "timeline": {"bin_s": 0.1, "ok": [2, 2], "failed": [0, 1], "max_latency_ms": [1.0, 2.0]},
             "injections": [{"signal": "SIGKILL", "t_inject_s": 0.1, "failed_requests": 1, "failed_attempts": 3,
                             "clients": 2, "clients_recovered": 2, "detect_ms": 20.0, "inject_to_ready_ms": 400.0}]}
    return {"schema": schema.SCHEMA, "run": "test",
            "meta": {"host": "node-0a1b", "slurm_job": "1", "date": "2026-12-08 00:00:00", "python": "3.11",
                     "numpy": "2.0", "cpu": "cpu", "cpus_allocated": 4, "gpus": [], "device": "cpu",
                     "wall_seconds": 1.0},
            "model": {"backend": "numpy", "weights": "$IMV_DATA/serving_reliability/actor.npz"}, "settings": {},
            "not_run": [], "events": [{"t_s": 0.0, "replica": 0, "kind": "spawn"}],
            "monitor": {"gpu": {"0": {"t_s": [0.0, 0.5], "utilization_pct": [1.0, 2.0]}}},
            "sweep": [level], "scale": [dict(level, replicas=1)], "fault": paced, "failover": copy.deepcopy(paced)}


def test_good_file_passes():
    assert schema.validate(good_file()) == []


def damage(change):
    data = good_file()
    change(data)
    return schema.validate(data)


@pytest.mark.parametrize("change, word", [
    (lambda d: d.update(schema="other/9"), "schema"),
    (lambda d: d.pop("monitor"), "monitor"),
    (lambda d: d["meta"].update(host="compute-17.example.org"), "pseudonym"),
    (lambda d: d["meta"].pop("slurm_job"), "slurm_job"),
    (lambda d: d["model"].update(weights="/data/group/actor.npz"), "private"),
    (lambda d: d["sweep"][0].update(p99_ms=0.5), "ascending"),
    (lambda d: d["sweep"][0].update(throughput_rps=99.0), "throughput"),
    (lambda d: d["sweep"][0].update(quantiles_ms=[1.0]), "101"),
    (lambda d: d["sweep"][0].pop("clients"), "clients"),
    (lambda d: d["scale"][0].pop("replicas"), "replicas"),
    (lambda d: d["fault"].update(requests_failed=0), "ok + failed"),
    (lambda d: d["fault"]["timeline"].update(ok=[2]), "length"),
    (lambda d: d["fault"]["timeline"].update(ok=[2, 1]), "one time"),
    (lambda d: d["failover"]["injections"][0].update(clients_recovered=3), "recovered"),
    (lambda d: d["fault"]["injections"][0].update(inject_to_ready_ms=5.0), "before detection"),
    (lambda d: d["fault"]["injections"][0].pop("signal"), "signal"),
    (lambda d: d["monitor"]["gpu"]["0"].update(t_s=[0.0]), "differ"),
    (lambda d: d["events"].append({"kind": "ready"}), "event"),
])
def test_damage_is_found(change, word):
    problems = damage(change)
    assert problems and any(word in p for p in problems), problems


@pytest.mark.parametrize("path", sorted(RESULTS.glob("*.json")), ids=lambda p: p.name)
def test_real_results_files(path):
    data = json.loads(path.read_text())
    if "schema" not in data:  # raw request files have no schema; check their shape only
        assert {"t_ms", "latency_us", "ok", "attempts", "endpoint", "client"} <= set(data)
        assert len({len(data[k]) for k in ("t_ms", "latency_us", "ok", "attempts", "endpoint", "client")}) == 1
        return
    assert schema.validate(data) == []
