"""Shared setup of the tests: eager PyTorch on the CPU, the upstream `src` folder on the import path."""
import os
import sys

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")  # eager mode: same random streams as the reference code
os.environ.setdefault("WANDB_MODE", "disabled")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from infrastructure import pytorch_util as ptu  # noqa: E402

ptu.init_gpu(use_gpu=False)
torch.set_default_dtype(torch.float32)

OB, AC = 3, 2  # tiny observation and action sizes


def batch(b=6, ob=OB, ac=AC, seed=0, done_every=3):
    g = np.random.default_rng(seed)
    obs = g.normal(size=(b, ob)).astype(np.float32)
    nobs = g.normal(size=(b, ob)).astype(np.float32)
    act = g.uniform(-0.9, 0.9, size=(b, ac)).astype(np.float32)
    rew = -g.integers(0, 2, size=b).astype(np.float32)
    done = (np.arange(b) % done_every == 0).astype(np.float32)
    t = lambda x: torch.as_tensor(x)
    return t(obs), t(act), t(rew), t(nobs), t(done)


def adam(params):
    return torch.optim.Adam(params, lr=1e-3)
