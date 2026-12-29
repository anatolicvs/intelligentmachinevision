"""TensorBoard logging of the LoRA fine-tune: folder rule, scalars, and the hook into lerobot-train."""

from __future__ import annotations

import inspect

from vla.flux3_action import train


class Cfg:
    def __init__(self, out):
        self.output_dir = out

    def to_dict(self):
        return {"batch_size": 8, "steps": 40}


def scalars(path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(path))
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


def test_log_dir_rule(monkeypatch, tmp_path):
    monkeypatch.delenv("TENSORBOARD_ROOT", raising=False)
    assert train.log_dir(tmp_path / "out", "round1") == tmp_path / "out" / "tensorboard"
    monkeypatch.setenv("TENSORBOARD_ROOT", str(tmp_path / "tb"))
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    assert train.log_dir(tmp_path / "out", "round1") == tmp_path / "tb" / "flux3_action" / "round1_123"
    monkeypatch.delenv("SLURM_JOB_ID")
    assert train.log_dir(tmp_path / "out", "round1") == tmp_path / "tb" / "flux3_action" / "round1"


def test_logger_writes_every_number(monkeypatch, tmp_path):
    monkeypatch.delenv("TENSORBOARD_ROOT", raising=False)
    monkeypatch.setenv("TB_RUN", "smoke_round1")
    log = train.TensorBoardLogger(Cfg(tmp_path))
    log.log_dict({"loss": 0.5, "video_mse": 0.4, "action_mse": 0.2, "grad_norm": 1.5, "lr": 1e-4,
                  "samples_per_s": 3.0, "gpu_mem_gb": 70.0, "flag": True, "name": "x"}, step=5)
    log.log_dict({"eval_loss": 0.3}, step=5, mode="eval")
    log.finish()
    tags = scalars(tmp_path / "tensorboard")
    assert tags["train/loss"] == [(5, 0.5)] and tags["eval/eval_loss"] == [(5, 0.30000001192092896)]
    assert {"train/video_mse", "train/action_mse", "train/grad_norm", "train/lr", "train/samples_per_s",
            "train/gpu_mem_gb"} <= set(tags)
    assert "train/flag" not in tags and "train/name" not in tags


def test_eval_summary_goes_into_the_run(monkeypatch, tmp_path):
    monkeypatch.delenv("TENSORBOARD_ROOT", raising=False)
    summary = {"round1": {"red": {"n": 10, "rate": 0.3, "wilson95": [0.1, 0.6]}}}
    path = train.log_eval(summary, "smoke_round1", 40, tmp_path)
    tags = scalars(path)
    assert tags["eval/round1/red/success_rate"] == [(40, 0.30000001192092896)]
    assert tags["eval/round1/red/episodes"] == [(40, 10.0)]


def test_logger_has_the_methods_lerobot_train_calls():
    from lerobot.common.trackio_utils import TrackioLogger

    src = inspect.getsource(__import__("lerobot.scripts.lerobot_train", fromlist=["x"]))
    called = {m for m in ("log_dict", "log_policy", "log_video", "finish") if f"trackio_logger.{m}(" in src}
    assert called == {"log_dict", "log_policy", "log_video", "finish"}
    for m in called:
        assert hasattr(train.TensorBoardLogger, m) and hasattr(TrackioLogger, m)
    assert "trackio_logger = TrackioLogger(cfg)" in src


def parse_recipe(path):
    """Parse a recipe the way lerobot-train does; returns the EMA config or the parser error."""
    import subprocess
    import sys

    from vla.flux3_action import pins

    code = ("from lerobot.configs import parser\n"
            "from lerobot.configs.train import TrainPipelineConfig\n"
            "@parser.wrap()\n"
            "def f(cfg: TrainPipelineConfig):\n"
            "    print('EMA', type(cfg.ema).__name__, cfg.ema.decay)\n"
            "f()\n")
    vae, text = pins.BASE_DIR / "video_vae.safetensors", pins.BASE_DIR / "text_encoder"
    args = [f"--config_path={path}", f"--policy.path={pins.HUB_DIR}", f"--policy.video_vae_id={vae}",
            f"--policy.text_encoder_id={text}", "--dataset.repo_id=local/x", "--dataset.root=unused"]
    r = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=600)
    return r.stdout + r.stderr


def test_recipe_copy_parses_in_lerobot_07(tmp_path):
    import pytest

    from vla.flux3_action import pins

    if not (pins.HUB_DIR / "lora.json").exists():
        pytest.skip("local DROID package missing: run vla.flux3_action.fetch")
    assert "are not valid for WarmupEMAConfig" in parse_recipe(pins.HUB_DIR / "lora.json")
    for steps, decay in ((10_000, 0.999), (1_500, 1 - 10 / 1_500)):
        recipe = train.write_recipe(pins.HUB_DIR / "lora.json", tmp_path / "lora.json", steps)
        assert recipe["ema"] == {"type": "constant", "decay": decay}
        assert f"EMA ConstantEMAConfig {decay}" in parse_recipe(tmp_path / "lora.json")
