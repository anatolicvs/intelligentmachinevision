"""Tests of the model-free parts of integrations/compvla: the open-loop errors and the training-log reader.

Run (from the repository root):
  pixi run --frozen python -m pytest -q -p no:cacheprovider integrations/compvla/tests
NumPy only. No GPU, no model weights, no data set.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "vla"))

import open_loop_metrics as om  # noqa: E402
import train_report as tr  # noqa: E402
from vla_lab import compvla_methods as cm  # noqa: E402


def label_chunks(rng, frames: int = 40, steps: int = 25) -> np.ndarray:
    """Chunks with the action layout of the data set and labels from the rule of the paper."""
    actions = np.zeros((frames, steps, om.ACTION_SIZE))
    actions[..., :6] = rng.normal(size=(frames, steps, 6)) * 0.05
    actions[..., 6] = rng.uniform(size=(frames, steps)) > 0.5
    wrench = rng.normal(size=(frames * steps, 6)) * np.array([0.3, 0.3, 0.3, 6.0, 6.0, 6.0])
    wrench[: frames * steps // 3] *= 0.02   # one third without contact
    k, d = cm.compliance_labels(wrench)
    actions[..., 7:13] = k.reshape(frames, steps, 6)
    actions[..., 13:19] = d.reshape(frames, steps, 6)
    actions[..., 19:] = rng.normal(size=(frames, steps, 7))
    return actions, wrench.reshape(frames, steps, 6)


# --- open-loop errors -----------------------------------------------------------------------------------------------


def test_commanded_force_of_a_label_is_the_demonstrated_force():
    """The label stores the force as a spring deflection: k_low * d gives it back (paper Sec. 4.1)."""
    rng = np.random.default_rng(0)
    actions, wrench = label_chunks(rng)
    force = np.linalg.norm(wrench[..., 3:], axis=-1)
    torque = np.linalg.norm(wrench[..., :3], axis=-1)
    assert om.commanded_force(actions)[force >= 1.0] == pytest.approx(wrench[..., 3:][force >= 1.0])
    assert np.all(om.commanded_force(actions)[force < 1.0] == 0.0)
    assert om.commanded_torque(actions)[torque >= 0.1] == pytest.approx(wrench[..., :3][torque >= 0.1])


def test_a_perfect_prediction_has_no_error():
    rng = np.random.default_rng(1)
    actions, _ = label_chunks(rng)
    pad = np.zeros(actions.shape[:2], dtype=bool)
    errors = om.chunk_errors(actions, actions, pad)
    assert set(errors) == set(om.ERROR_UNITS)
    assert all(np.all(values == 0.0) for values in errors.values())


def test_force_error_of_the_no_contact_baseline_is_the_label_force():
    """A position-only policy with a perfect motion misses exactly the force of the demonstration."""
    rng = np.random.default_rng(2)
    actions, _ = label_chunks(rng)
    pad = np.zeros(actions.shape[:2], dtype=bool)
    baseline = om.no_contact_baseline(actions)
    errors = om.chunk_errors(baseline, actions, pad)
    label_force = np.linalg.norm(om.commanded_force(actions), axis=-1).mean(axis=1)
    assert errors["force"] == pytest.approx(label_force)
    assert np.all(errors["linear_velocity"] == 0.0) and np.all(errors["gripper_wrong"] == 0.0)
    assert errors["displacement"] == pytest.approx(np.linalg.norm(actions[..., 16:19], axis=-1).mean(axis=1))
    assert np.all(baseline[..., 10:13] == 500.0) and np.all(baseline[..., 7:10] == 30.0)


def test_joint_targets_do_not_count():
    rng = np.random.default_rng(3)
    actions, _ = label_chunks(rng)
    changed = actions.copy()
    changed[..., 19:] += 5.0
    errors = om.chunk_errors(changed, actions, np.zeros(actions.shape[:2], dtype=bool))
    assert all(np.all(values == 0.0) for values in errors.values())


def test_steps_after_the_episode_end_do_not_count():
    rng = np.random.default_rng(4)
    actions, _ = label_chunks(rng, frames=6)
    wrong = actions.copy()
    wrong[:, 10:, 3:6] += 1.0   # an error of sqrt(3) m/s on steps 10 to 24
    pad = np.zeros(actions.shape[:2], dtype=bool)
    assert om.chunk_errors(wrong, actions, pad)["linear_velocity"] == pytest.approx(np.sqrt(3.0) * 15 / 25)
    pad[:, 10:] = True
    assert np.all(om.chunk_errors(wrong, actions, pad)["linear_velocity"] == 0.0)
    pad[:] = True   # a chunk with no valid step gives 0, not a division by zero
    assert np.all(np.isfinite(om.chunk_errors(wrong, actions, pad)["linear_velocity"]))


def test_gripper_error_is_the_share_of_wrong_steps():
    actions = np.zeros((1, 25, om.ACTION_SIZE))
    predicted = actions.copy()
    predicted[0, :5, 6] = 0.9   # says "open" on 5 of 25 steps, the label says "closed"
    predicted[0, 5:, 6] = 0.4   # below 0.5 counts as closed
    errors = om.chunk_errors(predicted, actions, np.zeros((1, 25), dtype=bool))
    assert errors["gripper_wrong"] == pytest.approx([5 / 25])


def test_contact_counts():
    rng = np.random.default_rng(5)
    actions, _ = label_chunks(rng)
    pad = np.zeros(actions.shape[:2], dtype=bool)
    perfect = om.contact_counts(actions, actions, pad)
    assert perfect["recall"] == 1.0 and perfect["precision"] == 1.0 and perfect["miss"] == 0
    assert perfect["label_contact_steps"] == int((np.linalg.norm(actions[..., 16:19], axis=-1) > 0).sum())
    never = om.contact_counts(om.no_contact_baseline(actions), actions, pad)
    assert never["recall"] == 0.0 and never["precision"] is None and never["hit"] == 0
    noisy = actions.copy()
    noisy[..., 16:19] += 0.0005   # 0.9 mm of noise stays below the 1 mm threshold: no false alarm
    assert om.contact_counts(noisy, actions, pad)["false_alarm"] == 0


def test_smallest_contact_label_is_above_the_contact_threshold():
    """A contact label is at least 1 N / 500 N/m = 2 mm. The threshold of 1 mm is half of it."""
    _, d = cm.compliance_labels([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    assert np.linalg.norm(d[0, 3:]) == pytest.approx(0.002)
    assert om.CONTACT_SHIFT == pytest.approx(0.001)


def test_mean_action_baseline_repeats_one_action():
    rng = np.random.default_rng(6)
    actions, _ = label_chunks(rng, frames=3)
    mean = rng.normal(size=om.ACTION_SIZE)
    baseline = om.mean_action_baseline(actions, mean)
    assert baseline.shape == actions.shape and np.all(baseline == mean)


def test_wrong_shapes_are_refused():
    with pytest.raises(ValueError):
        om.chunk_errors(np.zeros((2, 25, 19)), np.zeros((2, 25, 19)), np.zeros((2, 25), dtype=bool))


# --- training log ---------------------------------------------------------------------------------------------------


def log_line(time: float, step: str, loss: float, lr: str = "2.5e-05") -> str:
    return (f"{time:.9f} INFO 2026-11-30 12:00:00 ot_train.py:441 step:{step} smpl:64K ep:198 epch:1.98 "
            f"loss:{loss:.3f} grdn:0.412 lr:{lr} updt_s:0.912 data_s:0.004")


def test_fresh_log_counts_lines_as_steps():
    lines = ["1764500000.0 INFO start", log_line(1764500050.0, "50", 0.9), log_line(1764500100.0, "100", 0.8),
             "1764500120.0 INFO Checkpoint policy after step 100", log_line(1764500150.0, "150", 0.7)]
    rows = tr.parse_log(lines, log_freq=50, save_freq=10000)
    assert [r["step"] for r in rows] == [50, 100, 150]
    assert [r["loss"] for r in rows] == [0.9, 0.8, 0.7]
    assert rows[0]["lr"] == 2.5e-05 and rows[0]["update_seconds"] == 0.912 and rows[0]["data_seconds"] == 0.004


def test_resumed_log_starts_at_its_checkpoint():
    """LeRobot prints step 20,050 as "20K". The start is the nearest multiple of save_freq."""
    lines = [log_line(10.0, "20K", 0.05), log_line(60.0, "20K", 0.04), log_line(110.0, "20K", 0.03)]
    rows = tr.parse_log(lines, log_freq=50, save_freq=10000)
    assert [r["step"] for r in rows] == [20050, 20100, 20150]


def test_rounded_steps():
    assert tr.rounded_step("950") == 950 and tr.rounded_step("2K") == 2000 and tr.rounded_step("1M") == 1_000_000


def test_a_later_job_replaces_the_steps_after_its_checkpoint():
    first = [{"step": s, "loss": 1.0} for s in range(50, 12001, 50)]      # stopped at step 12,000
    second = [{"step": s, "loss": 0.5} for s in range(10050, 14001, 50)]  # continued from the checkpoint of step 10,000
    curve = tr.merge_jobs([first, second])
    assert [r["step"] for r in curve] == list(range(50, 14001, 50))
    assert all(r["loss"] == 1.0 for r in curve if r["step"] <= 10000)
    assert all(r["loss"] == 0.5 for r in curve if r["step"] > 10000)
    assert tr.merge_jobs([[], first]) == first


def test_lines_without_metrics_are_skipped():
    assert tr.parse_log(["no time here", "1.0 INFO loading the data set", ""], 50, 10000) == []


def test_gpu_peak_reads_one_gpu_or_a_group(tmp_path):
    """The job script writes the GPU indices of a task with commas: "0" or "2,3"."""
    (tmp_path / "gpu_7.csv").write_text("0, 0, 1000, 10\n0, 1, 2000, 20\n0, 2, 41000, 90\n0, 3, 43000, 70\n30, 2, 42000, 80\n")
    (tmp_path / "Erase_7.gpu").write_text("2,3\n")
    (tmp_path / "Pivot_7.gpu").write_text("1\n")
    group = tr.gpu_peak(tmp_path, "Erase")
    assert group == {"gpu_count_of_the_task": [2], "memory_peak_mib_one_gpu": 43000, "load_mean_percent": 80.0}
    single = tr.gpu_peak(tmp_path, "Pivot")
    assert single == {"gpu_count_of_the_task": [1], "memory_peak_mib_one_gpu": 2000, "load_mean_percent": 20.0}
    assert tr.gpu_peak(tmp_path, "PnP")["memory_peak_mib_one_gpu"] is None
