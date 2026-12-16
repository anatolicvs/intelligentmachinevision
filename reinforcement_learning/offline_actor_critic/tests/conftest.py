"""Test setup (ours, Apache-2.0): the course code imports its packages by top-level name (agents, configs, ...).

So the tests put src/ on sys.path. They run on the CPU, and torch.compile is off: the tests replay the random
numbers of an update, and compiled code draws other random numbers than eager code.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.append(str(Path(__file__).resolve().parents[1]))  # ogbench_export.py, ogbench_policy.py

import infrastructure.pytorch_util as ptu  # noqa: E402

torch._dynamo.config.disable = True
ptu.device = torch.device("cpu")
torch.set_default_dtype(torch.float32)
