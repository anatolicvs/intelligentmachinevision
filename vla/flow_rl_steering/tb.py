# SPDX-License-Identifier: Apache-2.0
"""TensorBoard event files for every training loop of the lesson.

Folder: $TENSORBOARD_ROOT/flow_rl_steering/<name>_<SLURM_JOB_ID>. Without TENSORBOARD_ROOT the folder is
<output dir>/tensorboard/<name>_<job>. View: tensorboard --logdir "$TENSORBOARD_ROOT/flow_rl_steering"
"""
from __future__ import annotations

import json
import os
import pathlib

import torch
from torch.utils.tensorboard import SummaryWriter

LESSON = "flow_rl_steering"


def writer(out_dir, name: str, hparams: dict | None = None) -> SummaryWriter:
    root = os.environ.get("TENSORBOARD_ROOT")
    base = pathlib.Path(root) / LESSON if root else pathlib.Path(out_dir) / "tensorboard"
    w = SummaryWriter(str(base / f"{name}_{os.environ.get('SLURM_JOB_ID', 'local')}"))
    if hparams is not None:
        w.add_text("hparams", "```\n" + json.dumps(hparams, indent=1, default=str) + "\n```", 0)
    return w


def gpu_memory_gib() -> float:
    """Peak memory that PyTorch allocated on the current GPU (torch.cuda.max_memory_allocated), in GiB."""
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
