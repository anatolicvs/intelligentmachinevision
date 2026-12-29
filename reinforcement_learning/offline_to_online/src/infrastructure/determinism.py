"""Exact repeats of one training run (lesson addition, ours, Apache-2.0).

The seeds of the run fix the batches, the noise and the start states. Two parts can still change the weights:
  1. The GPU kernels that torch.compile generates. Two runs of one seed separate within the first steps.
     train_offline_online.py --deterministic 1 uses the built-in kernels of PyTorch in their place. The CUDA graph of
     the update stays on.
  2. The CPU type. MuJoCo, NumPy and OpenBLAS run on the CPU, and the last bit of a number can depend on its kernels.
     The online phase learns from these numbers. So an exact repeat needs the same GPU type and the same CPU type.
"""
import torch


def use_builtin_kernels() -> None:
    """No torch.compile: each operation runs with its built-in kernel."""
    torch._dynamo.config.disable = True
