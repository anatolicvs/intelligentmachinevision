"""Tests of vla/tools/openpi_train_log.py (lesson E, training path check).

Run from the repository root:
  pixi run --frozen python -m pytest -q vla/tests/test_openpi_train_log.py
No GPU and no openpi: the log lines are synthetic, in the format of openpi scripts/train.py:262-267.
"""

import json
import sys
from pathlib import Path

import pytest

VLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLA / "tools"))
import openpi_train_log as tl  # noqa: E402

LOG = """\
100.000 12:00:00.000 [I] Running on: gpu-node-1 (train.py:196)
160.000 Step 0: loss=0.5000, grad_norm=2.1000, param_norm=1802.2000
185.000 Step 50: loss=0.1200, grad_norm=0.9000, param_norm=1802.2100
190.000 Progress on: 60it/200it rate:2.0it/s remaining: 01:10
210.000 Step 100: loss=0.0800, grad_norm=0.7000, param_norm=1802.2300
235.000 Step 150: loss=0.0600, grad_norm=0.6000, param_norm=1802.2500
240.000 12:02:20.000 [I] Waiting for checkpoint manager to finish (train.py:275)
"""


def test_parse_steps_reads_time_step_and_values():
    rows = tl.parse_steps(LOG.splitlines())
    assert [row["step"] for row in rows] == [0, 50, 100, 150]
    assert rows[0] == {"time": 160.0, "step": 0, "loss": 0.5, "grad_norm": 2.1, "param_norm": 1802.2}
    assert tl.parse_steps(["no step here", "12.0 Step x: loss=1"]) == []


def test_read_lines_drops_the_carriage_return_of_the_progress_bar(tmp_path):
    """openpi writes "<time> \\rStep 0: ..." (job 26018133). str.splitlines would cut the time from the step."""
    log = tmp_path / "train.log"
    log.write_text("160.5 \rStep 0: grad_norm=2.5111, loss=0.1829, param_norm=1379.6764\n185.0 \rStep 50: loss=0.0900\n")
    rows = tl.parse_steps(tl.read_lines(log))
    assert [(row["time"], row["step"], row["loss"]) for row in rows] == [(160.5, 0, 0.1829), (185.0, 50, 0.09)]


def test_steps_per_second_leaves_out_the_compile_step():
    """Step 0 took 60 s (compile). The rate is 100 steps in 50 s between step 50 and step 150."""
    rows = tl.parse_steps(LOG.splitlines())
    assert tl.steps_per_second(rows) == pytest.approx(2.0)
    assert tl.steps_per_second(rows[:2]) is None   # one row after step 0: no rate


def test_gpu_peaks():
    lines = ["0,412,0", "15,23000,22500", "30,24010,23500", "45,,0", "bad line"]
    assert tl.gpu_peaks(lines) == {"gpu_peak_total_mib": 24010, "gpu_peak_process_mib": 23500}
    assert tl.gpu_peaks([]) == {"gpu_peak_total_mib": 0, "gpu_peak_process_mib": 0}


def make_checkpoint(root: Path, step: int, items=("params", "train_state", "assets")) -> None:
    for item in items:
        (root / str(step) / item).mkdir(parents=True)
        (root / str(step) / item / "data.bin").write_bytes(b"x" * 100)


def test_checkpoint_rows_list_the_saved_steps(tmp_path):
    make_checkpoint(tmp_path, 999)
    make_checkpoint(tmp_path, 500, items=("params",))
    (tmp_path / "wandb_id.txt").write_text("x")
    rows = tl.checkpoint_rows(tmp_path)
    assert [row["step"] for row in rows] == [500, 999]
    assert rows[1] == {"step": 999, "items": ["assets", "params", "train_state"], "files": 3, "bytes": 300}
    assert tl.checkpoint_rows(tmp_path / "missing") == []


def test_summary_verifies_only_with_lower_loss_and_saved_parameters(tmp_path):
    rows = tl.parse_steps(LOG.splitlines())
    make_checkpoint(tmp_path, 199)
    good = tl.summary(rows, tl.gpu_peaks(["15,23000,22500"]), tl.checkpoint_rows(tmp_path), {"job": "1"})
    assert good["verdict"] == "training path verified"
    assert (good["first_step"], good["first_loss"], good["last_step"], good["last_loss"]) == (0, 0.5, 150, 0.06)
    assert good["steps_per_second"] == 2.0 and good["job"] == "1" and good["gpu_peak_process_mib"] == 22500
    assert good["loss_curve"] == [[0, 0.5], [50, 0.12], [100, 0.08], [150, 0.06]]
    assert tl.summary(rows, {}, [])["verdict"] == "training path NOT verified"              # no checkpoint
    assert tl.summary(rows[::-1], {}, tl.checkpoint_rows(tmp_path))["verdict"] == "training path NOT verified"  # loss goes up
    assert tl.summary([], {}, tl.checkpoint_rows(tmp_path))["verdict"] == "training path NOT verified"          # no log


def test_main_writes_the_json_and_sets_the_exit_code(tmp_path, monkeypatch, capsys):
    (tmp_path / "train.log").write_text(LOG)
    (tmp_path / "gpu.csv").write_text("15,23000,22500\n")
    make_checkpoint(tmp_path / "exp", 199)
    out = tmp_path / "figures" / "train_check.json"
    argv = ["openpi_train_log.py", "--log", str(tmp_path / "train.log"), "--gpu", str(tmp_path / "gpu.csv"),
            "--checkpoints", str(tmp_path / "exp"), "--out", str(out), "--extra", '{"steps": 200}']
    monkeypatch.setattr(sys, "argv", argv)
    assert tl.main() == 0
    saved = json.loads(out.read_text())
    assert saved["verdict"] == "training path verified" and saved["steps"] == 200 and saved["checkpoints"][0]["step"] == 199
    assert "loss_curve" not in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*argv[:6], str(tmp_path / "none"), *argv[7:]])
    assert tl.main() == 1
