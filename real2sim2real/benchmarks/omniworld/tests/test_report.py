"""Report: counts of finished stages, failed scenes and retries from small hand-written result files."""
import json

import pytest

from real2sim2real.benchmarks.omniworld.run import good_poses, report


def test_report_counts_failures_and_retries(tmp_path):
    ok = {"ok": True, "seconds": 5.0, "failed_attempts": []}
    bad = {"ok": False, "seconds": 2.0, "failed_attempts": ["x", "x"], "error": "x"}
    scenes = {
        "a_split-1": {"stages": {"capture.images": ok, "poses.colmap": {**ok, "failed_attempts": ["crash"]},
                                 "metric.mono_depth": ok},
                      "poses": {"registered": 100, "ate_over_path": 0.02, "focal_px_gt_range": [500.0, 550.0]}},
        "b_split-2": {"stages": {"capture.images": ok, "poses.colmap": bad}, "poses": {"registered": 0}},
    }
    for m in ("vggt", "da3_metric", "pipeline"):
        (tmp_path / m).mkdir()
    for n, d in scenes.items():
        (tmp_path / "pipeline" / f"{n}.json").write_text(json.dumps(d))
    for n, v in (("a", 0.1), ("b", 0.3)):
        (tmp_path / "vggt" / f"{n}.json").write_text(json.dumps({"mono": {"abs_rel": v}}))
    r = report(tmp_path, tmp_path / "out.json")
    assert r["pipeline_stage_ok"] == {"capture.images": 2, "poses.colmap": 1, "metric.mono_depth": 1}
    assert r["pipeline_retries"] == 1
    a, b = r["pipeline_per_scene"]["a_split-1"], r["pipeline_per_scene"]["b_split-2"]
    assert a["failed_stage"] is None and a["focal_ratio_gt_max_over_min"] == pytest.approx(1.1) and a["colmap_seconds"] == 5.0
    assert b["failed_stage"] == "poses.colmap" and b["registered"] == 0
    assert r["summary"]["vggt"]["mono.abs_rel"]["mean"] == pytest.approx(0.2)
    assert r["summary"]["pipeline"]["poses.registered"]["mean"] == 50
    assert r["pipeline_good_poses"]["scenes"] == 0 and r["pipeline_good_poses"]["of"] == 2  # 2 % of the path is too much


def test_good_poses_needs_frames_and_a_small_path_error():
    assert good_poses({"registered": 99, "ate_over_path": 0.002})
    assert not good_poses({"registered": 87, "ate_over_path": 0.002})
    assert not good_poses({"registered": 100, "ate_over_path": 0.05})
    assert not good_poses({"registered": 0}) and not good_poses(None)
