# SPDX-License-Identifier: Apache-2.0
"""Run summaries, GPU windows, the fallback rule, and the Florence-2 box quantizer."""

import datetime
import math

import pytest

from integrations.policy_api import analysis, florence


def rec(stream, cap, recv, status="ok", target="remote"):
    return {"stream": stream, "capture_ts": cap, "recv_ts": recv, "status": status, "target": target,
            "server_ms": 10.0}


def test_run_summary_and_realtime_rule():
    recs = [rec(0, k, k + 0.2) for k in range(19)] + [rec(0, 19, 19.5, "timeout")]
    streams = [{"due": 20, "dropped_remote": 0, "dropped_local": 0}]
    s = analysis.run_summary(recs, streams, 10.0)
    assert (s["answered"], s["answered_share"], s["status_counts"]) == (19, 0.95, {"ok": 19, "timeout": 1})
    assert s["latency_ms"]["p95_ms"] == pytest.approx(200.0)
    assert analysis.realtime_ok(s, 250.0)
    assert not analysis.realtime_ok(s, 150.0)


def test_fallback_uses_local_answer_only_when_remote_is_late():
    # Remote: one answer each second, 1.0 s old on arrival. Local: two each second, 0.1 s old on arrival.
    recs = [rec(0, k, k + 1.0) for k in range(10)]
    recs += [rec(0, k / 2 + 0.25, k / 2 + 0.35, target="local") for k in range(20)]
    a = analysis.decision_ages(recs, 2.0, 2.0, 8.0, 0.5, use_local=False)
    b = analysis.decision_ages(recs, 2.0, 2.0, 8.0, 0.5, use_local=True)
    assert a["age_ms"]["p50_ms"] >= 1000 and a["local_share"] == 0.0
    assert b["age_ms"]["max_ms"] == pytest.approx(250.0)
    assert b["local_share"] == 1.0


def test_gpu_window(tmp_path):
    t0 = datetime.datetime(2026, 1, 1, 12, 0, 0)
    lines = []
    for k in range(10):
        ts = (t0 + datetime.timedelta(seconds=k)).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
        lines.append(f"{ts}, 0, {10 * k}, {1000 + k}, 143771, 300.5")
        lines.append(f"{ts}, 1, 50, 2000, 143771, [N/A]")
    p = tmp_path / "gpu.csv"
    p.write_text("\n".join(lines) + "\n")
    w = analysis.gpu_window(p, t0.timestamp() + 2, t0.timestamp() + 5)
    assert w["0"]["samples"] == 4
    assert w["0"]["util_mean"] == pytest.approx(35.0)
    assert w["0"]["mem_used_mib_max"] == 1005
    assert w["1"]["power_mean_w"] is None


def test_florence_quantizer_matches_transformers():
    torch = pytest.importorskip("torch")
    proc = pytest.importorskip("transformers.models.florence2.processing_florence2")

    class Tok:
        all_special_tokens = []

    pp = proc.Florence2PostProcessor({}, Tok())
    size = (1280, 720)
    boxes = [[0.0, 0.0, 1279.9, 719.9], [12.3, 45.6, 640.0, 360.0], [-5.0, 3.0, 2000.0, 719.0]]
    ref = pp.quantize(torch.tensor(boxes), size).tolist()
    assert [florence.quantize(b, size) for b in boxes] == [[int(v) for v in r] for r in ref]
    bins = [[0, 0, 999, 999], [10, 20, 500, 600]]
    deq = pp.dequantize(torch.tensor(bins), size).tolist()
    for b, r in zip(bins, deq):              # the processor returns the bin centers cut to integers
        assert [int(v) for v in florence.dequantize(b, size)] == r
    t = florence.target_text("dump truck", [128, 72, 640, 360], size)
    assert t == "dump truck<loc_100><loc_99><loc_500><loc_499>"    # float32: 72 / 0.72 = 99.99999
    assert not math.isnan(florence.dequantize([0, 0, 0, 0], size)[0])


def test_metrics_window_max_of_replica_and_of_sum(tmp_path):
    import json

    lines = []
    for t, (a, b) in enumerate([(0.2, 0.4), (0.7, 0.1), (0.5, 0.5)]):
        lines.append(json.dumps({"t": 100.0 + t, "lines": [
            f'ray_vllm_kv_cache_usage_perc{{ReplicaId="a"}} {a}', f'ray_vllm_kv_cache_usage_perc{{ReplicaId="b"}} {b}',
            'ray_serve_num_router_requests_total{x="1"} 5']}))
    lines.append(json.dumps({"t": 200.0, "error": "timeout"}))
    p = tmp_path / "m.jsonl"
    p.write_text("\n".join(lines) + "\n")
    w = analysis.metrics_window(p, 100.0, 101.5)
    k = w["ray_vllm_kv_cache_usage_perc"]
    assert k["max_replica"] == 0.7 and k["max_sum"] == pytest.approx(0.8) and k["scrapes"] == 2
    assert all("router" not in name for name in w)


def test_tensorboard_folder_follows_env(tmp_path, monkeypatch):
    from integrations.policy_api import tb

    monkeypatch.delenv("TENSORBOARD_ROOT", raising=False)
    assert tb.log_dir("run", tmp_path) == tmp_path / "tensorboard"
    monkeypatch.setenv("TENSORBOARD_ROOT", str(tmp_path / "tb"))
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    assert tb.log_dir("student_lora_seed0", tmp_path) == tmp_path / "tb" / "policy_api" / "student_lora_seed0_123"


def test_public_path_scrubs_imv_data(tmp_path, monkeypatch):
    from integrations.policy_api import pins

    monkeypatch.setenv("IMV_DATA", str(tmp_path))
    rec = {"adapter": str(tmp_path / "policy_api" / "runs" / "1" / "lora"), "n": 4, "note": "plain"}
    assert pins.public_path(rec) == {"adapter": "$IMV_DATA/policy_api/runs/1/lora", "n": 4, "note": "plain"}
