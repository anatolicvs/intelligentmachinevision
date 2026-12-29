"""The GRPO math of verl on a batch that fits on one page (ours; CPU, torch and numpy only).

verl computes advantages and the policy loss in verl/trainer/ppo/core_algos.py. This module does not copy that code.
It reads the source text of three upstream files at the pinned commit, takes the named functions out with `ast`
(decorators removed, bodies unchanged) and runs them on a hand-made batch:

  2 prompts x 4 answers, rewards in {0, 1}, answer lengths 2 to 5 tokens,
  log-probabilities of the rollout engine, of the policy before the update (old) and after it (new)

Every number of the batch is small enough to check by hand. tests/test_verl_lesson.py checks that the extracted
functions give the same numbers as the installed verl package, and checks the hand values.

Usage:
  python -m reinforcement_learning.verl.toy_core_algos --source DIR    # DIR: a verl source tree (the folder with verl/)
  python -m reinforcement_learning.verl.toy_core_algos --download      # the three files from GitHub at the pin
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import urllib.request
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import numpy as np
import torch

VERL_COMMIT = "da2978ea1dff19a50f3e19606c31db41f785eb78"
RAW = "https://raw.githubusercontent.com/verl-project/verl/{commit}/{path}"
FILES = {
    "torch_functional": "verl/utils/tensor/torch_functional.py",
    "core_algos": "verl/trainer/ppo/core_algos.py",
    "rollout_corr": "verl/trainer/ppo/rollout_corr_helper.py",
}
FUNCTIONS = {
    "torch_functional": ["masked_sum", "masked_mean", "masked_var", "masked_whiten"],
    "core_algos": ["compute_grpo_outcome_advantage", "compute_rloo_outcome_advantage", "compute_gdpo_outcome_advantage",
                   "agg_loss", "ppo_clip_ratios", "compute_policy_loss_vanilla", "kl_penalty", "kl_penalty_forward"],
    "rollout_corr": ["_parse_rollout_is_threshold", "compute_is_metrics", "compute_rollout_correction_weights"],
}


class AlgoConfig:  # a stand-in: compute_policy_loss_vanilla checks that its config is not an AlgoConfig
    pass


class ActorStub:
    """The four fields of verl's ActorConfig that the vanilla policy loss reads."""

    def __init__(self, clip_ratio=0.2, clip_ratio_low=None, clip_ratio_high=None, clip_ratio_c=3.0):
        self.clip_ratio, self.clip_ratio_low, self.clip_ratio_high = clip_ratio, clip_ratio_low, clip_ratio_high
        self.clip_ratio_c = clip_ratio_c
        self.global_batch_info: dict = {}

    def get(self, key, default=None):
        return getattr(self, key, default)


def read_sources(source: str | None = None, download: bool = False, commit: str = VERL_COMMIT) -> dict[str, str]:
    """The text of the three upstream files: from a local verl tree or from GitHub at the commit."""
    out = {}
    for key, rel in FILES.items():
        if download:
            with urllib.request.urlopen(RAW.format(commit=commit, path=rel), timeout=60) as resp:
                out[key] = resp.read().decode()
        else:
            out[key] = (Path(source) / rel).read_text()
    return out


def extract(text: str, names: list[str], namespace: dict) -> dict[str, Callable]:
    """Run the named top-level functions of a module text in `namespace`, without their decorators."""
    tree = ast.parse(text)
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            module = ast.Module(body=[node], type_ignores=[])
            exec(compile(module, filename=f"<verl:{node.name}>", mode="exec"), namespace)
            found[node.name] = namespace[node.name]
    missing = set(names) - set(found)
    if missing:
        raise KeyError(f"not in the upstream text: {sorted(missing)}")
    return found


def load(sources: dict[str, str]) -> SimpleNamespace:
    """The upstream functions, bound to each other as in verl."""
    verl_f: dict[str, Any] = {"torch": torch, "math": math}
    extract(sources["torch_functional"], FUNCTIONS["torch_functional"], verl_f)
    verl_F = SimpleNamespace(**{k: verl_f[k] for k in FUNCTIONS["torch_functional"]})
    # The rollout correction helper calls a distributed mean only when torch.distributed runs; here it does not.
    verl_F.distributed_masked_mean = verl_F.masked_mean
    ns: dict[str, Any] = {"torch": torch, "np": np, "math": math, "defaultdict": defaultdict, "Optional": Optional,
                          "Any": Any, "verl_F": verl_F, "AlgoConfig": AlgoConfig, "ActorConfig": ActorStub,
                          "SAFETY_BOUND": 20.0}
    funcs = extract(sources["core_algos"], FUNCTIONS["core_algos"], ns)
    funcs.update(extract(sources["rollout_corr"], FUNCTIONS["rollout_corr"], ns))
    return SimpleNamespace(verl_F=verl_F, **funcs)


def hand_batch() -> dict[str, torch.Tensor | np.ndarray]:
    """2 prompts x 4 answers. Rewards (1, 0, 0, 1) and (1, 1, 1, 0). Lengths (3, 5, 2, 4) and (4, 4, 3, 5)."""
    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    lengths = torch.tensor([3, 5, 2, 4, 4, 4, 3, 5])
    width = int(lengths.max())
    mask = (torch.arange(width)[None, :] < lengths[:, None]).float()
    # verl puts the outcome reward on the last answer token (token_level_rewards).
    token_rewards = torch.zeros(len(rewards), width)
    token_rewards[torch.arange(len(rewards)), lengths - 1] = rewards
    index = np.array(["p0"] * 4 + ["p1"] * 4, dtype=object)
    # Log-probabilities of each answer token. new - old makes ratios inside and outside the clip range 0.8..1.2.
    old = torch.log(torch.full((len(rewards), width), 0.5))
    shift = torch.tensor([0.0, 0.1, 0.3, -0.3, 1.5])          # ratio e^shift: 1.00, 1.11, 1.35, 0.74, 4.48
    new = old + shift[None, :].expand(len(rewards), width)
    rollout = old + torch.tensor([0.0, 0.05, -0.05, 0.9, -0.9])[None, :]  # the rollout engine rounds differently
    ref = old - 0.2
    return {"rewards": rewards, "lengths": lengths, "mask": mask, "token_rewards": token_rewards, "index": index,
            "old": old * mask, "new": new * mask, "rollout": rollout * mask, "ref": ref * mask}


def run_toy(fn: SimpleNamespace) -> dict:
    """Every step of one GRPO update on the hand-made batch, with verl's functions."""
    b = hand_batch()
    mask = b["mask"]
    out: dict[str, Any] = {}

    adv, _ = fn.compute_grpo_outcome_advantage(b["token_rewards"], mask, b["index"])
    out["grpo_advantage"] = adv[:, 0].tolist()
    adv_dr, _ = fn.compute_grpo_outcome_advantage(b["token_rewards"], mask, b["index"], norm_adv_by_std_in_grpo=False)
    out["dr_grpo_advantage"] = adv_dr[:, 0].tolist()
    rloo, _ = fn.compute_rloo_outcome_advantage(b["token_rewards"], mask, b["index"])
    out["rloo_advantage"] = rloo[:, 0].tolist()

    cfg = ActorStub(clip_ratio=0.2, clip_ratio_c=3.0)
    for mode in ("token-mean", "seq-mean-token-mean", "seq-mean-token-sum-norm"):
        loss, metrics = fn.compute_policy_loss_vanilla(b["old"], b["new"], adv, mask, loss_agg_mode=mode, config=cfg)
        out[f"pg_loss[{mode}]"] = float(loss)
    out["pg_metrics"] = metrics

    # The per-token loss matrix of the clipped objective, as verl forms it (core_algos.py, compute_policy_loss_vanilla).
    ratio = torch.exp(b["new"] - b["old"])
    out["ratio_row1"] = ratio[1].tolist()
    out["kl_k1_mean"] = float(fn.verl_F.masked_mean(fn.kl_penalty(b["new"], b["ref"], "k1"), mask))
    out["kl_k3_mean"] = float(fn.verl_F.masked_mean(fn.kl_penalty(b["new"], b["ref"], "low_var_kl"), mask))

    weights, is_metrics = fn.compute_rollout_correction_weights(b["old"] - b["rollout"], mask, rollout_is="token",
                                                                rollout_is_threshold=2.0)
    out["tis_weights_row1"] = weights[1].tolist()
    out["tis_metrics"] = {k: float(v) for k, v in is_metrics.items() if k in (
        "rollout_is_mean", "rollout_is_max", "rollout_is_min", "rollout_is_eff_sample_size", "rollout_is_ratio_fraction_high",
        "rollout_is_ratio_fraction_low")}
    return out


def print_toy(out: dict) -> None:
    print("GRPO advantage, group p0 (rewards 1 0 0 1):", [round(x, 4) for x in out["grpo_advantage"][:4]])
    print("GRPO advantage, group p1 (rewards 1 1 1 0):", [round(x, 4) for x in out["grpo_advantage"][4:]])
    print("Dr. GRPO (no std):                         ", [round(x, 4) for x in out["dr_grpo_advantage"]])
    print("RLOO:                                      ", [round(x, 4) for x in out["rloo_advantage"]])
    print("ratio new/old of answer 1 (5 tokens):     ", [round(x, 3) for x in out["ratio_row1"]])
    for k, v in out.items():
        if k.startswith("pg_loss"):
            print(f"{k:38s} {v:+.5f}")
    print("clip metrics:", {k: round(v, 4) for k, v in out["pg_metrics"].items()})
    print(f"KL to the reference, k1 {out['kl_k1_mean']:.5f}, k3 (low_var_kl) {out['kl_k3_mean']:.5f}")
    print("token TIS weights of answer 1 (cap 2.0):    ", [round(x, 4) for x in out["tis_weights_row1"]])
    print("TIS metrics:", {k: round(v, 4) for k, v in out["tis_metrics"].items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", help="a verl source tree at the pinned commit")
    group.add_argument("--download", action="store_true", help="read the files from GitHub at the pinned commit")
    ap.add_argument("--json", help="write the numbers to this file")
    args = ap.parse_args()
    out = run_toy(load(read_sources(args.source, args.download)))
    print_toy(out)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
