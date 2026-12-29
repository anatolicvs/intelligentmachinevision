"""`lerobot-train` with TensorBoard event files.

    torchrun --standalone --nproc-per-node=4 -m vla.flux3_action.train --config_path=PACKAGE/lora.json ...

The arguments are those of `lerobot-train`. LeRobot 0.7 hands its training metrics to a Trackio logger
(`lerobot/scripts/lerobot_train.py:567-568`, `:907`, `:930`). This entry point puts a TensorBoard writer in its
place; the training code does not change. Event files go to $TENSORBOARD_ROOT/flux3_action/<run>_<job id>, or to
<output_dir>/tensorboard without TENSORBOARD_ROOT. <run> is $TB_RUN, else the name of the output folder.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

LESSON = "flux3_action"


def write_recipe(src: str | Path, dst: str | Path, steps: int) -> dict:
    """The package recipe (lora.json) in the schema of LeRobot 0.7.

    LeRobot 0.7 does not parse the EMA block of the package, {"enable": true, "decay": 0.999}: the default EMA type
    has no such fields. The copy names the constant type. Its decay keeps the time constant at a tenth of the run,
    1 - 10 / steps, at most 0.999: the recipe value for its 10,000 steps.
    """
    recipe = json.loads(Path(src).read_text())
    recipe["ema"] = {"type": "constant", "decay": min(0.999, max(0.0, 1.0 - 10.0 / steps))}
    Path(dst).write_text(json.dumps(recipe, indent=1))
    return recipe


def log_dir(output_dir: str | Path, run: str) -> Path:
    root = os.environ.get("TENSORBOARD_ROOT")
    if not root:
        return Path(output_dir) / "tensorboard"
    job = os.environ.get("SLURM_JOB_ID")
    return Path(root) / LESSON / (f"{run}_{job}" if job else run)


class TensorBoardLogger:
    """The methods of lerobot.common.trackio_utils.TrackioLogger that lerobot-train calls."""

    def __init__(self, cfg) -> None:
        from torch.utils.tensorboard import SummaryWriter

        self.dir = log_dir(cfg.output_dir, os.environ.get("TB_RUN") or Path(cfg.output_dir).name)
        self.writer = SummaryWriter(str(self.dir))
        text = json.dumps(cfg.to_dict(), indent=1, default=str)
        self.writer.add_text("hparams", "    " + text.replace("\n", "\n    "), 0)
        self.writer.flush()

    def log_dict(self, d: dict, step: int | None = None, mode: str = "train",
                 custom_step_key: str | None = None) -> None:
        import torch

        for key, value in d.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.writer.add_scalar(f"{mode}/{key}", value, step)
        if mode == "train" and torch.cuda.is_available():
            self.writer.add_scalar("train/max_memory_allocated_gib", torch.cuda.max_memory_allocated() / 2**30,
                                   step)
        self.writer.flush()

    def log_policy(self, checkpoint_dir) -> None:
        pass

    def log_video(self, video_path: str, step: int, mode: str = "train") -> None:
        pass

    def finish(self) -> None:
        self.writer.close()


def log_eval(summary: dict, run: str, step: int, output_dir: str | Path) -> Path:
    """Success rates of a sim_eval summary (label -> task -> entry) into the run of a training."""
    from torch.utils.tensorboard import SummaryWriter

    path = log_dir(output_dir, run)
    with SummaryWriter(str(path)) as w:
        for label, tasks in summary.items():
            for task, e in tasks.items():
                w.add_scalar(f"eval/{label}/{task}/success_rate", e["rate"], step)
                w.add_scalar(f"eval/{label}/{task}/wilson95_low", e["wilson95"][0], step)
                w.add_scalar(f"eval/{label}/{task}/wilson95_high", e["wilson95"][1], step)
                w.add_scalar(f"eval/{label}/{task}/episodes", e["n"], step)
    return path


def main() -> None:
    import lerobot.scripts.lerobot_train as lerobot_train

    lerobot_train.TrackioLogger = TensorBoardLogger
    if not any(a.startswith("--trackio.enable") for a in sys.argv[1:]):
        sys.argv.append("--trackio.enable=true")
    lerobot_train.main()


if __name__ == "__main__":
    main()
