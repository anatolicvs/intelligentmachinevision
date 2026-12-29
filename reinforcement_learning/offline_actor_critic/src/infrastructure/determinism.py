"""Exact repeats of one training run (lesson addition, ours, Apache-2.0).

Two things change the weights of a run with a fixed seed:
  1. The GPU kernels that torch.compile generates. Two runs of one seed separate within the first steps, although
     the data and the noise are equal. The same run with the built-in kernels of PyTorch repeats in each bit.
  2. The evaluation. OGBench draws the start states from the generator of the environment. Without a seed, Gymnasium
     takes that seed from the operating system. FQL draws one noise vector for each evaluation step from the same
     generator as the training. An episode of another length then shifts all later training noise.
run.py --deterministic removes both: PyTorch uses its built-in kernels only, and each evaluation gets its own seed
and gives the generators back unchanged.
"""
import contextlib
import hashlib

import numpy as np
import torch


def use_builtin_kernels() -> None:
    """No torch.compile: each operation runs with its built-in kernel. The updates of this lesson need no operation
    without a fixed order of its sums. The test: torch.use_deterministic_algorithms(True) stops at no operation and
    gives the same weights, but it costs about 40 % of the speed. So this mode does not switch it on."""
    torch._dynamo.config.disable = True


def evaluation_seed(seed: int, step: int) -> int:
    """One seed for the evaluation of run `seed` at training step `step`."""
    return int(np.random.SeedSequence([seed, step]).generate_state(1)[0])


@contextlib.contextmanager
def evaluation_rng(env, seed: int, step: int):
    """Inside: NumPy, PyTorch and the environment start from evaluation_seed(seed, step). After: the state of the
    NumPy and PyTorch generators is the same as before, so the evaluation cannot change the training."""
    numpy_state, torch_state = np.random.get_state(), torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    s = evaluation_seed(seed, step)
    np.random.seed(s)
    torch.manual_seed(s)
    env.reset(seed=s)  # fixes the start states of all later resets of this evaluation
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def state_digest(state_dict: dict) -> str:
    """SHA-256 over the name, the type, the shape and the bytes of each tensor, in the order of the names.
    Two runs have equal digests only if each weight is equal in each bit."""
    h = hashlib.sha256()
    for name in sorted(state_dict):
        x = state_dict[name].detach().cpu().contiguous()
        h.update(f"{name}|{x.dtype}|{tuple(x.shape)}|".encode())
        h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
