"""Load the loss and advantage functions of OpenRLHF without its heavy imports (ours).

The top-level modules of OpenRLHF import DeepSpeed, Ray and vLLM. A test or a Kaggle notebook needs only a few pure
PyTorch functions. This loader reads the source files of the pinned commit (a local folder or the raw GitHub URL),
takes the named functions and classes out with `ast`, and runs only their source code. No line of the upstream code
changes.

    fns = load(source="third_party/OpenRLHF")          # or load(source=RAW_URL)
    fns["DPOLoss"](beta=0.1)(...)
    fns["compute_advantages_and_returns"](experiences, args)
"""

from __future__ import annotations

import ast
import itertools
import logging
import os
import types
import urllib.request
from types import SimpleNamespace
from typing import Optional, Tuple, Union

COMMIT = "83b31eca3a5cf17afb46263cb33d518f519cffb9"
RAW_URL = f"https://raw.githubusercontent.com/OpenRLHF/OpenRLHF/{COMMIT}"

# file -> top-level names to take
WANTED = {
    "openrlhf/models/utils.py": ["KL_IS_WEIGHT_CLIP", "compute_approx_kl", "compute_reward", "masked_mean"],
    "openrlhf/models/loss.py": ["aggregate_loss", "PolicyLoss", "ValueLoss", "PairWiseLoss", "LogExpLoss", "DPOLoss"],
    "openrlhf/trainer/ppo_utils/length_penalty.py": ["apply_overlong_penalty", "apply_stop_properly_penalty",
                                                      "apply_length_penalties"],
}
# methods of class RemoteExperienceMaker in openrlhf/trainer/ppo_utils/experience_maker.py
MAKER = "openrlhf/trainer/ppo_utils/experience_maker.py"
MAKER_METHODS = ["compute_advantages_and_returns", "get_advantages_and_returns", "get_cumulative_returns"]


def read(source: str, rel: str) -> str:
    if source.startswith("http"):
        with urllib.request.urlopen(f"{source}/{rel}", timeout=60) as r:
            return r.read().decode()
    with open(os.path.join(source, rel)) as f:
        return f.read()


def take(src: str, names: list[str], cls: str | None = None) -> str:
    """Source code of the named top-level definitions (or of the named methods of class `cls`)."""
    tree = ast.parse(src)
    body = tree.body
    if cls is not None:
        body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body
    lines = src.splitlines()
    out = []
    for node in body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            name = node.targets[0].id if isinstance(node.targets[0], ast.Name) else None
        if name in names:
            start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
            seg = lines[start - 1: node.end_lineno]
            if cls is not None:  # dedent the method to module level
                pad = len(seg[0]) - len(seg[0].lstrip())
                seg = [s[pad:] for s in seg]
            out.append("\n".join(seg))
    missing = set(names) - {n for n in names if any(f"def {n}" in o or f"class {n}" in o or o.startswith(n)
                                                     for o in out)}
    if missing:
        raise KeyError(f"not found in upstream source: {sorted(missing)}")
    return "\n\n\n".join(out)


def load(source: str = RAW_URL) -> dict:
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F

    ns: dict = {"torch": torch, "nn": nn, "F": F, "dist": dist, "Optional": Optional, "Tuple": Tuple,
                "Union": Union, "List": list, "itertools": itertools, "logger": logging.getLogger("openrlhf")}
    for rel, names in WANTED.items():
        exec(compile(take(read(source, rel), names), f"{source}/{rel}", "exec"), ns)
    exec(compile(take(read(source, MAKER), MAKER_METHODS, cls="RemoteExperienceMaker"), f"{source}/{MAKER}", "exec"),
         ns)

    def compute_advantages_and_returns(experiences, args, kl_coef: float):
        """Run the upstream method with a stand-in `self` that holds only what the method reads."""
        maker = SimpleNamespace(strategy=SimpleNamespace(args=args), advantage_estimator=args.algo.advantage.estimator,
                                kl_ctl=SimpleNamespace(value=kl_coef))
        maker.get_advantages_and_returns = types.MethodType(ns["get_advantages_and_returns"], maker)
        maker.get_cumulative_returns = types.MethodType(ns["get_cumulative_returns"], maker)
        return ns["compute_advantages_and_returns"](maker, experiences)

    ns["compute_advantages_and_returns_bound"] = compute_advantages_and_returns
    return ns


def make_args(estimator: str, n: int, gamma: float = 1.0, lambd: float = 1.0, no_std_norm: bool = False):
    """The part of the training arguments that compute_advantages_and_returns reads."""
    return SimpleNamespace(
        algo=SimpleNamespace(advantage=SimpleNamespace(estimator=estimator, gamma=gamma, lambd=lambd,
                                                       no_std_norm=no_std_norm)),
        rollout=SimpleNamespace(n_samples_per_prompt=n, max_new_tokens=None),
        reward=SimpleNamespace(clip_range=(-10, 10), overlong_buffer_len=None, stop_properly_penalty_coef=None),
        data=SimpleNamespace(max_len=2048),
    )


def make_experience(rewards, kl, mask, index, values=None):
    """The fields of an Experience that compute_advantages_and_returns reads and writes."""
    return SimpleNamespace(rewards=rewards, kl=kl, action_mask=mask, index=index, values=values, info={},
                           advantages=None, returns=None)
