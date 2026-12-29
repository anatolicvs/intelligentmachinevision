"""Post-train GR00T-N1-2B with the upstream script scripts/gr00t_finetune.py, one seed on one GPU.

The upstream script fixes the seed (TrainingArguments(seed=42), gr00t_finetune.py:188) and, for --num-gpus 1,
sets CUDA_VISIBLE_DEVICES=0 (gr00t_finetune.py:230). This wrapper loads the script as a module and calls its
main() with two changes only: the seed comes from --seed, and the GPU stays the one that CUDA_VISIBLE_DEVICES
names. All other arguments go to the upstream Config unchanged (tyro).

TensorBoard: a callback writes loss, grad norm, learning rate, samples/s and GPU memory at each logging step,
and the settings once, to $TENSORBOARD_ROOT/gr00t_n1/<--tb-name>_<SLURM_JOB_ID> (without TENSORBOARD_ROOT:
<output dir>/tensorboard). --log-eval adds the held-out MSE of an open-loop result file to the same folder.

    CUDA_VISIBLE_DEVICES=2 python -m vla.gr00t_n1.finetune --seed 2 --tb-name posttrain_cansort_b192_seed2 -- \\
        --dataset-path DIR --output-dir DIR --embodiment-tag gr1 --max-steps 3000 --batch-size 192
    python -m vla.gr00t_n1.finetune --log-eval FT_DIR RESULT.json
    python -m vla.gr00t_n1.finetune --from-state FT_DIR LOGDIR     # events from trainer_state.json of a finished run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

from vla.gr00t_n1 import pins


def load_upstream_script():
    path = pins.upstream_dir() / "scripts" / "gr00t_finetune.py"
    spec = importlib.util.spec_from_file_location("gr00t_finetune_upstream", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod      # tyro reads the field docs with inspect, which needs the module here
    spec.loader.exec_module(mod)
    return mod


def tensorboard_dir(name: str, output_dir: str) -> Path:
    root = os.environ.get("TENSORBOARD_ROOT")
    if not root:
        return Path(output_dir) / "tensorboard"
    return Path(root) / "gr00t_n1" / f"{name}_{os.environ.get('SLURM_JOB_ID', 'local')}"


def make_callback(logdir: Path, settings: dict):
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from transformers import TrainerCallback

    class TensorBoardLog(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.writer = SummaryWriter(str(logdir))
            self.writer.add_text("settings", "\n".join(f"    {k}: {v}" for k, v in settings.items()))
            self.batch = args.per_device_train_batch_size * args.gradient_accumulation_steps
            self.last = (time.time(), state.global_step)

        def on_log(self, args, state, control, logs=None, **kwargs):
            step, now = state.global_step, time.time()
            for k in ("loss", "grad_norm", "learning_rate", "epoch"):
                if logs and k in logs:
                    self.writer.add_scalar(f"train/{k}", logs[k], step)
            if step > self.last[1]:
                self.writer.add_scalar("perf/samples_per_s", (step - self.last[1]) * self.batch / (now - self.last[0]),
                                       step)
            self.last = (now, step)
            if torch.cuda.is_available():
                self.writer.add_scalar("gpu/max_memory_allocated_gib", torch.cuda.max_memory_allocated() / 2**30, step)
            self.writer.flush()

        def on_train_end(self, args, state, control, **kwargs):
            self.writer.close()

    return TensorBoardLog()


def log_eval(ft_dir: str, result_file: str, logdir: str | None = None) -> None:
    """The held-out MSE (recorded instruction, mean over episodes and noise samples) at the last training step."""
    import numpy as np
    from torch.utils.tensorboard import SummaryWriter

    record = json.loads((Path(ft_dir) / "lesson_finetune.json").read_text())
    step = json.loads((Path(ft_dir) / "trainer_state.json").read_text())["global_step"]
    res = json.loads(Path(result_file).read_text())
    rows = [r for r in res["rows"] if r["mode"] == "correct"]
    w = SummaryWriter(logdir or os.path.expandvars(record["tensorboard_dir"]))
    for g in rows[0]["mse"]:
        w.add_scalar(f"eval/{res['dataset']}_mse_{g}", float(np.mean([r["mse"][g] for r in rows])), step)
    w.close()


def from_state(ft_dir: str, logdir: str) -> None:
    """Event files from trainer_state.json of a run without the callback: the same values, logged every 10 steps."""
    from torch.utils.tensorboard import SummaryWriter

    state = json.loads((Path(ft_dir) / "trainer_state.json").read_text())
    record = json.loads((Path(ft_dir) / "lesson_finetune.json").read_text())
    w = SummaryWriter(logdir)
    w.add_text("settings", "\n".join(f"    {k}: {v}" for k, v in record.items()))
    for h in state["log_history"]:
        for k in ("loss", "grad_norm", "learning_rate", "epoch"):
            if k in h:
                w.add_scalar(f"train/{k}", h[k], h["step"])
        if "train_samples_per_second" in h:
            w.add_scalar("perf/samples_per_s", h["train_samples_per_second"], h["step"])
    w.add_scalar("gpu/max_memory_allocated_gib", record["max_memory_allocated_gib"], state["global_step"])
    w.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tb-name", default=None, help="TensorBoard run name, e.g. posttrain_cansort_b192_seed0")
    ap.add_argument("--log-eval", nargs=2, metavar=("FT_DIR", "RESULT"))
    ap.add_argument("--from-state", nargs=2, metavar=("FT_DIR", "LOGDIR"))
    ap.add_argument("upstream_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.log_eval:
        log_eval(*a.log_eval)
        return 0
    if a.from_state:
        from_state(*a.from_state)
        return 0
    assert a.seed is not None, "--seed is required for post-training"
    args = a.upstream_args[1:] if a.upstream_args[:1] == ["--"] else a.upstream_args

    import tyro

    mod = load_upstream_script()
    config = tyro.cli(mod.Config, args=args)
    assert config.num_gpus == 1, "one process per GPU: use --num-gpus 1"

    original = mod.TrainingArguments

    def training_arguments(**kwargs):
        assert kwargs["seed"] == 42, "upstream seed changed: check gr00t_finetune.py:188"
        kwargs["seed"] = a.seed
        return original(**kwargs)

    mod.TrainingArguments = training_arguments
    logdir = tensorboard_dir(a.tb_name or f"posttrain_seed{a.seed}", config.output_dir)
    import gr00t.experiment.runner as runner

    create_trainer = runner.TrainRunner.create_trainer

    def create_trainer_with_log(self, *pargs, **kwargs):
        trainer = create_trainer(self, *pargs, **kwargs)
        trainer.add_callback(make_callback(logdir, {"seed": a.seed, **vars(config),
                                                    "upstream_commit": pins.UPSTREAM_COMMIT}))
        return trainer

    runner.TrainRunner.create_trainer = create_trainer_with_log
    t0 = time.time()
    mod.main(config)
    import torch

    gib = 2**30
    record = {"seed": a.seed, "upstream_args": [pins.portable(x) for x in args], "wall_s": round(time.time() - t0, 1),
              "upstream_commit": pins.UPSTREAM_COMMIT, "gpu": torch.cuda.get_device_name(0),
              "max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 2),
              "max_memory_reserved_gib": round(torch.cuda.max_memory_reserved() / gib, 2),
              "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / gib, 2),
              "tensorboard_dir": pins.portable(str(logdir))}
    with open(f"{config.output_dir}/lesson_finetune.json", "w") as f:
        json.dump(record, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
