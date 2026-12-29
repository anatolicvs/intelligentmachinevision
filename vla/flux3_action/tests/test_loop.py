"""Gateway messages, the episode loop with and without real-time execution, and the success intervals."""

from __future__ import annotations

import math
import socket
import threading
import time

import numpy as np
import pytest

from vla.flux3_action import gateway, pins, sim_eval


def test_array_round_trip_is_exact():
    rng = np.random.default_rng(0)
    for a in (rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), rng.standard_normal((32, 8)).astype(np.float32)):
        b = gateway.unpack_array(gateway.pack_array(a))
        assert b.dtype == a.dtype and b.shape == a.shape and np.array_equal(a, b)


class EchoPolicy:
    """Stand-in for the model: action k = state + k, gripper = mean wrist pixel / 255."""
    name = "echo"

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def predict(self, obs):
        out = np.asarray(obs["state"], np.float32)[None] + np.arange(pins.CHUNK, dtype=np.float32)[:, None]
        out[:, 7] = obs["images"][pins.CAMERA_KEYS[0]].mean() / 255.0
        return out


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_gateway_serves_the_policy_and_adds_the_delay():
    pytest.importorskip("websockets")
    policy, port, ready = EchoPolicy(), free_port(), threading.Event()
    threading.Thread(target=gateway.serve, args=(policy, "127.0.0.1", port, ready), daemon=True).start()
    assert ready.wait(10)
    obs = {"images": {k: np.full((360, 640, 3), 51, np.uint8) for k in pins.CAMERA_KEYS},
           "state": np.arange(8, dtype=np.float32), "task": "put the red cube in the bowl"}
    fast = gateway.Client(f"ws://127.0.0.1:{port}", delay_s=0.0)
    np.testing.assert_array_equal(fast.predict(obs), EchoPolicy().predict(obs))
    times = []
    for _ in range(3):
        fast.predict(obs)
        times.append(fast.last["total_s"])
    t_fast = min(times)
    slow = gateway.Client(f"ws://127.0.0.1:{port}", delay_s=0.15)
    slow.predict(obs)
    assert slow.last["total_s"] >= 0.15 and slow.last["total_s"] - t_fast > 0.14
    assert policy.resets == 2  # the first request of each client resets the policy
    fast.close()
    slow.close()


class LineEnv:
    """1-D stand-in for FrankaBowlEnv: success when joint 0 reaches 10."""
    task, instruction, max_steps = "red", "reach", 300

    def __init__(self):
        self.render, self.t, self.q, self.log = False, 0, np.zeros(8, np.float32), []

    def reset(self, seed):
        self.t, self.q, self.log = 0, np.zeros(8, np.float32), []

    def state(self):
        return self.q.copy()

    def observe(self):
        obs = {"state": self.q.copy()}
        if self.render:
            obs.update({c: np.zeros((2, 2, 3), np.uint8) for c in ("wrist", "left", "right")})
        return obs

    def step(self, a):
        self.q = np.asarray(a, np.float32).copy()
        self.t += 1
        self.log.append(float(self.q[0]))
        return self.observe(), self.success() or self.t >= self.max_steps

    def success(self):
        return self.q[0] >= 10


class RampPolicy:
    """Chunk k-th action: joint 0 = state + (k + 1) * 0.5; optional fixed latency."""
    def __init__(self, latency=0.0):
        self.latency = latency

    def reset(self):
        pass

    def predict(self, obs):
        time.sleep(self.latency)
        a = np.repeat(np.asarray(obs["state"], np.float32)[None], pins.CHUNK, axis=0)
        a[:, 0] += 0.5 * np.arange(1, pins.CHUNK + 1)
        return a


def test_synchronous_episode_executes_whole_chunks():
    env = LineEnv()
    r = sim_eval.rollout(env, RampPolicy(), seed=0)
    assert r["success"] and r["steps"] == 20 and r["chunks"] == 1
    assert env.log[:3] == [0.5, 1.0, 1.5]


def test_realtime_episode_holds_during_latency_and_skips_ahead():
    env = LineEnv()
    r = sim_eval.rollout(env, RampPolicy(latency=0.08), seed=0, realtime=True)
    wait = math.ceil(r["latency_s"][0] * pins.FPS)
    assert wait == 2
    # the arm holds its start command for the wait, then the chunk continues at action index `wait`
    assert env.log[:wait] == [0.0] * wait
    assert env.log[wait] == 0.5 * (wait + 1)
    assert r["success"] and r["steps"] == 20


class TargetEnv(LineEnv):
    """LineEnv whose goal for joint 0 is the seed."""
    max_steps = 64

    def reset(self, seed):
        super().reset(seed)
        self.goal = seed

    def success(self):
        return self.q[0] >= self.goal


class BatchRampPolicy(RampPolicy):
    def predict_batch(self, observations):
        return np.stack([self.predict(o) for o in observations])


def test_lockstep_episodes_equal_single_episodes():
    jobs = [("red", 10), ("red", 20), ("red", 1000)]  # done after 1 chunk, after 2 chunks, never (step limit)
    singles = []
    for _, seed in jobs:
        env = TargetEnv()
        singles.append((sim_eval.rollout(env, BatchRampPolicy(), seed=seed), env.log))
    envs = [TargetEnv() for _ in jobs]
    batch = sim_eval.rollout_batch(envs, BatchRampPolicy(), jobs)
    for (single, log), r, env in zip(singles, batch, envs):
        assert (r["success"], r["steps"], r["chunks"]) == (single["success"], single["steps"], single["chunks"])
        assert env.log == log
    assert [r["steps"] for r in batch] == [20, 40, 64]
    assert batch[0]["batch_sizes"] == [3, 2]  # the first episode leaves the batch after its first chunk


def test_hold_policy_never_moves():
    env = LineEnv()
    env.max_steps = 64
    r = sim_eval.rollout(env, sim_eval.HoldPolicy(), seed=0)
    assert not r["success"] and r["steps"] == 64 and r["chunks"] == 2


@pytest.mark.parametrize("k,n,lo,hi", [(0, 10, 0.0, 0.2775), (5, 10, 0.2366, 0.7634), (95, 100, 0.8882, 0.9785)])
def test_wilson_interval(k, n, lo, hi):
    a, b = sim_eval.wilson(k, n)
    assert a == pytest.approx(lo, abs=1e-4) and b == pytest.approx(hi, abs=1e-4)


def test_summary_and_failure_selection(tmp_path):
    rows = [{"label": "r1", "task": t, "seed": s, "success": s % 3 == 0, "steps": 10, "latency_s": [0.5, 0.7],
             "server_s": []} for t in ("red", "green") for s in range(6)]
    (tmp_path / "part0.jsonl").write_text("".join(__import__("json").dumps(r) + "\n" for r in rows))
    table = sim_eval.summarize(sim_eval.load_runs(tmp_path))
    assert table["r1"]["red"]["success"] == 2 and table["r1"]["all"]["n"] == 12
    assert table["r1"]["all"]["chunk_latency_s"]["p50"] == pytest.approx(0.6)
    sim_eval.main(["failures", "--runs", str(tmp_path), "--out", str(tmp_path / "seeds.txt")])
    lines = (tmp_path / "seeds.txt").read_text().split("\n")
    assert lines[:4] == ["green 1", "green 2", "green 4", "green 5"] and len([x for x in lines if x]) == 8


def test_chw01_handles_readonly_msgpack_array():
    from vla.flux3_action import runner

    arr = np.full((4, 6, 3), 255, dtype=np.uint8)
    ro = gateway.unpack_array(gateway.pack_array(arr))
    assert not ro.flags.writeable
    t = runner.chw01(ro)
    assert t.shape == (3, 4, 6) and float(t.min()) == 1.0 and float(t.max()) == 1.0


def test_report_scrubs_paths_and_rejects_nan(tmp_path):
    import json

    from vla.flux3_action import report

    run = tmp_path / "smoke"
    (run / "data" / "round2").mkdir(parents=True)
    (run / "eval").mkdir(parents=True)
    (run / "train_cost.tsv").write_text("round2\t4\t32\t20\t725\n")
    (run / "probe.tsv").write_text("32\t0\t89.39\t22.23\t143771\n48\t1\tnan\tnan\t143771\n")
    (run / "data" / "round2" / "collect_report.json").write_text(json.dumps({
        "args": {"extra_seeds_file": str(run / "new_seeds.txt")}, "episodes": 12,
    }))
    out = tmp_path / "out"
    assert report.main(["--run", str(run), "--out", str(out)]) == 0
    tr = json.loads((out / "training.json").read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert tr["round2"]["data"]["args"]["extra_seeds_file"] == "$FLUX3_ACTION_ROOT/runs/smoke/new_seeds.txt"
    assert tr["probe"][1]["peak_allocated_gib"] is None and tr["probe"][1]["update_s"] is None
