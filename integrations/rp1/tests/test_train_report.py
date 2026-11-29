"""Tests on the training report (ours). No simulator and no TensorBoard file."""

import numpy as np

import train_report as tr


def test_tenth_means():
    first, last = tr.tenth_means(np.arange(100.0))
    assert first == 4.5 and last == 94.5
    assert tr.tenth_means(np.array([3.0])) == (3.0, 3.0)


def _scalars(values):
    steps = np.arange(len(values))
    return {"mean_reward": (steps, np.asarray(values, dtype=float))}


def test_report_says_if_the_reward_rises(tmp_path):
    up = tr.build_report(tmp_path, _scalars(np.linspace(-5.0, 2.0, 200)), {"slurm_job": "1"})
    down = tr.build_report(tmp_path, _scalars(np.linspace(2.0, -5.0, 200)), {"slurm_job": "1"})
    assert up["reward_rises"] and up["status"] == "training path verified"
    assert not down["reward_rises"] and down["status"] == "reward did not rise"
    assert "not a trained policy" in up["note"]
    assert up["series"]["mean_reward"]["samples"] == 200


def test_report_lists_checkpoints(tmp_path):
    (tmp_path / "model_0.pt").write_bytes(b"x")
    (tmp_path / "exported").mkdir()
    (tmp_path / "exported" / "policy.onnx").write_bytes(b"x")
    report = tr.build_report(tmp_path, _scalars([0.0, 1.0]), {})
    assert report["checkpoints"] == ["model_0.pt"]
    assert report["exported"] == ["policy.onnx"]


def test_report_knows_the_upstream_length(tmp_path):
    short = tr.build_report(tmp_path, _scalars(np.linspace(-5.0, 2.0, 600)), {})
    full = tr.build_report(tmp_path, _scalars(np.linspace(-5.0, 2.0, tr.UPSTREAM_ITERATIONS)), {})
    assert not short["full_length"] and "not a trained policy" in short["note"]
    assert full["full_length"] and "upstream run length" in full["note"]
