# SPDX-License-Identifier: Apache-2.0
"""Tests of the run and score tools of the Stereo_VO integration (own code). No compiled program needed.

Run from the repository root:  python -m pytest -q integrations/stereo_vo/tests
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np

from integrations.stereo_vo import evaluate, sequences
from integrations.stereo_vo.numpy_vo.geometry import make_pose, so3_exp

HERE = pathlib.Path(__file__).resolve().parents[1]


def path(n=60, seed=0):
    """A smooth seeded camera path: camera-to-world poses."""
    rng = np.random.default_rng(seed)
    yaw = np.cumsum(rng.normal(0, 0.01, n))
    pos = np.cumsum(np.column_stack([np.sin(yaw), np.zeros(n), np.cos(yaw)]) * 0.05, axis=0)
    return np.stack([make_pose(so3_exp([0.0, y, 0.0]), p) for y, p in zip(yaw, pos)])


def test_kitti_poses_file_round_trip(tmp_path):
    gt = path()
    gt = make_pose(so3_exp([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 3.0])) @ gt     # a world frame far from the first camera
    text = sequences.kitti_poses(gt)
    rel = np.loadtxt(text.splitlines(), ndmin=2).reshape(-1, 3, 4)
    expect = np.linalg.inv(gt[0]) @ gt
    assert np.allclose(rel, expect[:, :3, :], atol=1e-8)
    assert np.allclose(rel[0], np.eye(4)[:3], atol=1e-12)


def test_twin_vo_trajectory_reader_fills_gaps_with_nan(tmp_path):
    gt = path(20)
    lines = [f"{k} " + " ".join(f"{x:.9f}" for x in gt[k, :3, :].ravel()) for k in range(20) if k != 7]
    f = tmp_path / "t.txt"
    f.write_text("\n".join(lines) + "\n")
    est = evaluate.load_kitti_txt(f, 20)
    assert np.isnan(est[7]).all() and np.allclose(est[3], gt[3], atol=1e-8)


def test_scores_of_a_perfect_and_a_scaled_estimate():
    gt = path(80)
    world = make_pose(so3_exp([0.3, -0.2, 0.5]), np.array([4.0, -1.0, 2.0]))
    perfect = np.linalg.inv(world) @ gt               # the same path in another world frame
    rec = evaluate.score_run(perfect, gt)
    assert rec["ate_se3_m"] < 1e-9 and rec["ate_start_m"] < 1e-9 and rec["rpe_metric_m"] < 1e-9
    scaled = perfect.copy()
    scaled[:, :3, 3] *= 1.02                          # a stereo rig with a 2 % depth bias
    rec = evaluate.score_run(scaled, gt)
    assert abs(rec["scale_ratio"] - 1.02) < 1e-6
    # RPE over 5 frames without a scale fit: 2 % of a 5-frame step of 0.25 m is 5 mm.
    assert abs(rec["rpe_metric_m"] - 0.02 * 0.25) < 5e-4
    assert abs(rec["end_m"] - 0.02 * np.linalg.norm(gt[-1, :3, 3] - gt[0, :3, 3])) < 1e-6


def test_calib_yaml_has_the_rig():
    text = sequences.calib_yaml({"fx": 240.0, "fy": 240.0, "cx": 319.5, "cy": 239.5, "baseline_m": 0.075}, "x/meta.json")
    assert "fx: 240.000000000" in text and "stereo_baseline: 0.075000000" in text and "pnp_only_ransac_px: 0.5" in text


def test_notebook_pipeline_svg_is_current():
    # The notebook holds the tile figure as text (no file reads in the browser): it must match a fresh render.
    proc = subprocess.run([sys.executable, str(HERE / "figures.py"), "--check"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_results_files_hold_no_host_names():
    for f in (HERE / "results").glob("*.json"):
        text = f.read_text()
        assert '"host"' not in text
        json.loads(text)
