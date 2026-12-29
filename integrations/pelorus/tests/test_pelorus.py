"""Tests of the Pelorus lesson. The tests that need the wheel or the built page skip without them.

    $PELORUS_HOME/venv/bin/python -m pytest -q integrations/pelorus
"""

import json
import os
import pathlib
import subprocess
import sys
import threading
import types
import urllib.request

import numpy as np
import pytest

from integrations.pelorus import benchmark, serve
from integrations.plain_slam import rig

HERE = pathlib.Path(benchmark.HERE)


def make_cloud(xyz, t):
    dtype = np.dtype({"names": ["x", "y", "z", "i", "t"], "formats": ["<f4", "<f4", "<f4", "<f4", "<f8"],
                      "offsets": [0, 4, 8, 12, 16], "itemsize": 24})
    raw = np.zeros(len(xyz), dtype)
    raw["x"], raw["y"], raw["z"], raw["t"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], t
    fields = [types.SimpleNamespace(name=n, offset=o) for n, o in (("x", 0), ("timestamp", 16))]
    return types.SimpleNamespace(data=raw.tobytes(), point_step=24, fields=fields)


def test_cloud_arrays_reads_points_and_times_and_drops_empty_returns():
    xyz = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [4.0, 0.0, 0.0]])
    t = benchmark.metrics.np.array([10.0, 10.1, 10.2, 10.3])
    p, times = benchmark.cloud_arrays(make_cloud(xyz, t))
    assert np.allclose(p, xyz[[0, 3]]) and np.allclose(times, [10.0, 10.3])


def fake_run(shift=0.0):
    t = np.linspace(0.0, 10.0, 101)
    pos = np.stack([t, np.sin(t), np.zeros_like(t)], axis=1)
    q = np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1))
    return {"t": t, "p": pos + shift, "q": q, "ms": np.full(len(t), 5.0), "scans": 101,
            "truth": np.concatenate([t[:, None], pos, q], axis=1)}


def test_score_is_zero_for_the_truth_and_ignores_a_constant_offset():
    for shift in (0.0, 3.0):
        s = benchmark.score(fake_run(shift))
        assert s["ate_rmse"] < 1e-9 and s["rpe_1s_trans_rmse"] < 1e-9 and s["poses"] == 101


def test_score_sees_a_late_stamp():
    r = fake_run()
    r["t"] = r["t"] - 0.05
    assert benchmark.score(r)["rpe_1s_trans_rmse"] > 1e-3


def test_config_matches_the_simulated_rig():
    text = benchmark.CONFIG.read_text()
    assert np.allclose(benchmark.T_BL, rig.LidarConfig().t_bl)
    assert text.count("translation = [100mm, 0mm, 150mm]") == 2
    assert f"gravity = {rig.G_NODE}" in text
    assert f'"{benchmark.CLOUD}"' in text and f'"{benchmark.IMU}"' in text


def test_results_file_holds_five_seeds_and_its_means():
    r = json.loads(benchmark.RESULTS.read_text())
    for m in r["methods"].values():
        ate = [s["ate_rmse"] for s in m["seeds"]]
        assert len(ate) == 5 and max(ate) < 0.5
        assert np.isclose(np.mean(ate), m["summary"]["ate_rmse"]["mean"])


def test_server_sends_wasm_with_its_type(tmp_path):
    import functools
    import http.server

    (tmp_path / "a.wasm").write_bytes(b"\0asm")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(serve.NoCacheHandler, directory=tmp_path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/a.wasm") as r:
        assert r.headers["Content-Type"] == "application/wasm" and r.headers["Cache-Control"] == "no-store"
    server.shutdown()


@pytest.mark.parametrize("script", ["build_web.sh", "serve_web.sh", "fetch_demo.sh"])
def test_shell_scripts_parse(script):
    assert subprocess.run(["bash", "-n", str(HERE / script)]).returncode == 0


def test_pelorus_accepts_the_config():
    cli = pathlib.Path(sys.executable).with_name("pelorus")
    if not cli.exists():
        pytest.skip("the wheel pelorus_cli is not in this environment")
    out = subprocess.run([str(cli), "config", "verify", str(benchmark.CONFIG)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_browser_reported_the_loop():
    proof = benchmark.HOME / "proof" / "sim_loop_seed0_40s.json"
    if not proof.exists():
        pytest.skip("web_proof.py has not run here")
    m = json.loads(proof.read_text())
    assert m["done"] and not m["errors"] and not m["console_errors"] and m["scans"] >= 390
