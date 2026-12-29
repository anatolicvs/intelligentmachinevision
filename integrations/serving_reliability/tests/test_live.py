"""The real loop on one CPU: a supervised server process, HTTP requests, a crash, a hang and a drain.

Uses the NumPy backend with random weights, so it needs no checkpoint and no PyTorch.
"""

import pathlib
import signal
import sys
import time

import numpy as np
import pytest

from integrations.serving_reliability import loadgen, monitor, policy_net, supervisor

REPO = pathlib.Path(__file__).resolve().parents[3]
SEED = 11


def wait_for(condition, timeout_s=30.0):
    end = time.time() + timeout_s
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def replica(tmp_path):
    events, port = [], supervisor.free_port()
    command = [sys.executable, "-m", "integrations.serving_reliability.server", "--backend", "numpy",
               "--port", str(port), "--seed", str(SEED), "--max-batch", "8", "--load-delay-s", "1.0"]
    unit = supervisor.Replica(0, command, port, events, log_path=str(tmp_path / "server.log"), cwd=str(REPO),
                              rules=supervisor.Rules(start_timeout_s=60.0))
    unit.start()
    yield unit
    unit.stop()


def kinds(unit):
    return [e["kind"] for e in unit.events]


def test_alive_before_ready_then_correct_answers(replica):
    port = replica.port
    assert wait_for(lambda: supervisor.probe_ready(port, 0.2) == "not_ready")  # the process listens, the model loads
    assert loadgen.fetch(port, "/healthz")[0] == 200
    assert loadgen.fetch(port, "/readyz")[0] == 503
    assert loadgen.fetch(port, "/act", body=b"\0" * (policy_net.OBS_DIM * 4))[0] == 503
    assert replica.wait_ready(60.0)
    assert loadgen.fetch(port, "/readyz") == (200, b"ready\n")
    weights = policy_net.random_weights(SEED)
    obs = policy_net.sample_observations(weights, 5, seed=1)
    for row, expected in zip(obs, policy_net.forward(weights, obs)):
        status, payload = loadgen.fetch(port, "/act", body=row.tobytes())
        assert status == 200
        np.testing.assert_allclose(np.frombuffer(payload, dtype="<f4"), expected, atol=1e-5)
    assert loadgen.fetch(port, "/act", body=b"short")[0] == 400
    assert loadgen.fetch(port, "/nothing")[0] == 404
    counters = monitor.scrape(port, timeout_s=2.0)
    assert counters["sr_ready"] == 1 and counters["sr_requests_total"] == 5 and counters["sr_bad_requests_total"] == 1
    assert counters["sr_load_seconds"] >= 1.0


def test_crash_and_hang_are_repaired_without_help(replica):
    assert replica.wait_ready(60.0)
    first_pid = replica.pid
    body = policy_net.sample_observations(policy_net.random_weights(SEED), 1)[0].tobytes()

    replica.inject(signal.SIGKILL)
    assert wait_for(lambda: "exit_detected" in kinds(replica), 5.0)
    assert wait_for(lambda: kinds(replica).count("ready") == 2, 60.0)
    assert replica.pid not in (None, first_pid)
    assert loadgen.fetch(replica.port, "/act", body=body)[0] == 200

    second_pid = replica.pid
    replica.inject(signal.SIGSTOP)  # the process lives but does not answer
    assert wait_for(lambda: monitor.read_process(second_pid)[0] == "T", 2.0)  # the kernel reports "stopped"
    assert wait_for(lambda: "hang_detected" in kinds(replica), 10.0)
    assert wait_for(lambda: kinds(replica).count("ready") == 3, 60.0)
    assert replica.pid not in (None, second_pid)
    assert loadgen.fetch(replica.port, "/act", body=body)[0] == 200
    assert monitor.read_process(second_pid) is None  # the hung process is gone


def test_sigterm_drains_and_exits_clean(replica):
    assert replica.wait_ready(60.0)
    process = replica.process
    replica.stop()
    assert process.returncode == 0
    assert "stopped" in kinds(replica)


def test_clients_recover_by_themselves(replica):
    assert replica.wait_ready(60.0)
    bodies = [row.tobytes() for row in policy_net.sample_observations(policy_net.random_weights(SEED), 8)]
    t_start, collect = loadgen.start_load([("127.0.0.1", replica.port)], bodies, clients=2, duration_s=6.0,
                                          processes=1, hz=20.0, deadline_s=0.5, lead_s=3.0)
    time.sleep(max(0.0, t_start + 1.0 - time.time()))
    replica.inject(signal.SIGKILL)
    result = collect()
    rec = result["records"]
    ok = rec["ok"] > 0
    assert ok.sum() > 20 and len(result["failed_attempts"]) > 0  # the fault was seen, and work went on
    for client in (0, 1):  # each client got answers again at the end, with no restart of the client
        assert ((rec["client"] == client) & ok & (rec["t_s"] > 4.5)).any()
    assert all(rec["latency_ms"][~ok] >= 400.0)  # a failed request used its deadline before it gave up
