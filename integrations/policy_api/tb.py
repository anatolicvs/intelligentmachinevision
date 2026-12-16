# SPDX-License-Identifier: Apache-2.0
"""TensorBoard event files of the training loops and the serving benchmark.

Folder: $TENSORBOARD_ROOT/policy_api/<run>_<job> (POLICY_API_JOB, else SLURM_JOB_ID), or <output folder>/tensorboard when TENSORBOARD_ROOT
is not set. View: tensorboard --logdir "$TENSORBOARD_ROOT/policy_api".
"""

from __future__ import annotations

import json
import os
import pathlib
import time

LESSON = "policy_api"


def log_dir(run: str, out_dir: pathlib.Path) -> pathlib.Path:
    root = os.environ.get("TENSORBOARD_ROOT")
    job = (os.environ.get("POLICY_API_JOB") or os.environ.get("SLURM_JOB_ID")
           or time.strftime("t%Y%m%d-%H%M%S"))
    return pathlib.Path(root) / LESSON / f"{run}_{job}" if root else pathlib.Path(out_dir) / "tensorboard"


def writer(run: str, out_dir: pathlib.Path, hparams: dict):
    """A SummaryWriter with the hyperparameters written once as text."""
    from torch.utils.tensorboard import SummaryWriter

    d = log_dir(run, out_dir)
    d.mkdir(parents=True, exist_ok=True)
    w = SummaryWriter(str(d))
    w.add_text("hparams", "```\n" + json.dumps(hparams, indent=1, default=str) + "\n```", 0)
    return w


def gpu_memory_gib() -> float:
    import torch

    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
