"""Runner: core split, retries, and a failed or crashed stage that must end as a result, not as a lost sequence."""
import json

import numpy as np
import pytest

from real2sim2real.benchmarks.omniworld import data as D
from real2sim2real.benchmarks.omniworld import run as R


@pytest.mark.parametrize("n,workers", [(64, 8), (72, 5), (3, 8)])
def test_core_shares_cover_all_cores(n, workers):
    shares = R.core_shares(list(range(n)), workers)
    assert len(shares) == workers and all(shares)
    assert {c for s in shares for c in s} == set(range(n))
    if n >= workers:
        assert sum(map(len, shares)) == n  # no core belongs to two workers


def test_run_stage_retries_and_keeps_the_errors():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("worker exit code -11")
        return {"n": 3}

    r = R.run_stage(flaky)
    assert r["ok"] and r["result"] == {"n": 3} and len(r["failed_attempts"]) == 1
    bad = R.run_stage(lambda: 1 / 0)
    assert not bad["ok"] and "ZeroDivisionError" in bad["error"] and len(bad["failed_attempts"]) == R.ATTEMPTS


def test_a_failed_colmap_stage_is_written_and_not_repeated(tmp_path, monkeypatch):
    from real2sim2real.core import dispatch
    monkeypatch.setenv("IMV_DATA", str(tmp_path / "imv"))
    meta = D.root() / "raw/metadata"
    meta.mkdir(parents=True)
    (meta / "omniworld_game_metadata.csv").write_text("UID,Metric Scale\n")
    seq = tmp_path / "abc_split-1"
    seq.mkdir()
    np.save(seq / "camera_poses.npy", np.tile(np.eye(4), (200, 1, 1)))
    seen = []

    def fake(b, plugin, params, timeout):
        plugin = getattr(plugin, "name", plugin)
        seen.append(plugin)
        assert timeout == R.STAGE_TIMEOUT_S
        if plugin == "poses.colmap":
            raise RuntimeError("worker exit code -11")
        return {}

    monkeypatch.setattr(dispatch, "run", fake)
    out = tmp_path / "run"
    R.pipeline_one(str(seq), str(out), "poses")
    R.pipeline_one(str(seq), str(out), "poses")  # the second call finds both stages in pipeline_stages/
    assert seen == ["capture.images", "poses.colmap", "poses.colmap"]
    R.pipeline_one(str(seq), str(out), "metric")
    res = json.loads((out / "pipeline" / "abc_split-1.json").read_text())
    assert res["poses"]["registered"] == 0 and "metric.mono_depth" not in res["stages"]


def test_colmap_runs_with_a_fixed_thread_count():
    from types import SimpleNamespace

    from real2sim2real.benchmarks.omniworld.colmap_threads import limit_threads
    seen = {}

    def options():
        return SimpleNamespace(num_threads=-1)

    lib = SimpleNamespace(
        SiftExtractionOptions=options, SiftMatchingOptions=options, IncrementalPipelineOptions=options,
        extract_features=lambda db, sift_options=None: seen.update(extract=sift_options),
        match_exhaustive=lambda db, sift_options=None: seen.update(match=sift_options),
        incremental_mapping=lambda db, options=None: seen.update(map=options))
    limit_threads(lib, 16)
    mine = SimpleNamespace(num_threads=-1, max_num_features=8192)  # as poses.colmap passes it
    lib.extract_features("db", sift_options=mine)
    lib.match_exhaustive("db")
    lib.incremental_mapping("db")
    assert seen["extract"] is mine and mine.max_num_features == 8192
    assert {k: v.num_threads for k, v in seen.items()} == {"extract": 16, "match": 16, "map": 16}
    spec = R.colmap_spec(16)
    assert spec.name == "poses.colmap" and spec.defaults["num_threads"] == 16 and spec.defaults["camera_model"] == "PINHOLE"
