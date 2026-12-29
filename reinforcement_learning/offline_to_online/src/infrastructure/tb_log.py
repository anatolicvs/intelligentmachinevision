"""TensorBoard event files of one run (torch.utils.tensorboard.SummaryWriter).

Folder: $TENSORBOARD_ROOT/offline_to_online/<method>_<variant>_seed<k>_<job id>, or <run folder>/tensorboard/...
when TENSORBOARD_ROOT is not set. View: tensorboard --logdir "$TENSORBOARD_ROOT/offline_to_online"
"""
import json
import os

import torch
from torch.utils.tensorboard import SummaryWriter

LESSON = "offline_to_online"


def make_writer(method: str, variant: str, seed: int, save_dir: str, hparams: dict) -> SummaryWriter:
    name = f"{method}_{variant}_seed{seed}_{os.environ.get('SLURM_JOB_ID', 'local')}"
    root = os.environ.get("TENSORBOARD_ROOT")
    logdir = os.path.join(root, LESSON, name) if root else os.path.join(save_dir, "tensorboard", name)
    writer = SummaryWriter(logdir)
    writer.add_text("hparams", "```\n" + json.dumps(hparams, indent=1, default=str) + "\n```", 0)
    return writer


def log_row(writer, prefix: str, row: dict, step: int) -> None:
    if writer is None:
        return
    for k, v in row.items():
        if k == "step" or isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        tag = k if not prefix or k.startswith(prefix + "/") else f"{prefix}/{k}"
        writer.add_scalar(tag, v, step)


def attach_grad_norms(agent: torch.nn.Module) -> dict:
    """Before each optimizer step, write the global gradient norm of its parameters into a GPU scalar.

    The hook is made of tensor operations only, so it also runs inside the recorded CUDA graph.
    Returns {"grad_norm/<network>": tensor}; read the tensors only when a row is logged.
    """
    norms = {}
    for name, opt in vars(agent).items():
        if not isinstance(opt, torch.optim.Optimizer):
            continue
        params = [p for g in opt.param_groups for p in g["params"]]
        buf = torch.zeros((), device=params[0].device)

        def hook(optimizer, args, kwargs, buf=buf, params=params):
            grads = [p.grad for p in params if p.grad is not None]
            if grads:
                buf.copy_(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))))

        opt.register_step_pre_hook(hook)
        norms["grad_norm/" + name.replace("_optimizer", "")] = buf
    return norms


def learning_rates(agent: torch.nn.Module) -> dict:
    return {"lr/" + name.replace("_optimizer", ""): float(opt.param_groups[0]["lr"])
            for name, opt in vars(agent).items() if isinstance(opt, torch.optim.Optimizer)}


def gpu_memory() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {"gpu/max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
            "gpu/memory_reserved_mib": torch.cuda.memory_reserved() / 2 ** 20}
