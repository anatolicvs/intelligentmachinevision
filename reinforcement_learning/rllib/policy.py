"""The trained RLlib policy as one plain torch module for deployment (ours).

An RLlib checkpoint keeps the observation filter (MeanStdFilter, an env-to-module connector) apart from the network
(the RLModule). A robot needs both. `DeployPolicy` joins them:
    x = clip((obs - mean) / (std + 1e-8), -10, 10)      # MeanStdFilter (utils/filter.py:401-406, Ray 2.61.0)
    action = clip(pi(actor_encoder(x))[:, :6], -15, 15)  # the mean of the Gaussian: no exploration noise
`check_against_rllib` compares it with RLModule.forward_inference on the same normalized input.
"""

from __future__ import annotations

import copy
import pathlib
import pickle

import numpy as np
import torch
from torch import nn

SMALL_NUMBER = 1e-8          # ray.rllib.utils.numpy.SMALL_NUMBER, used by the filter


def filter_stats(checkpoint: str | pathlib.Path) -> dict:
    """mean, std and clip of the MeanStdFilter inside an algorithm checkpoint."""
    from ray.rllib.utils.filter import RunningStat
    path = pathlib.Path(checkpoint) / "env_runner" / "env_to_module_connector" / "MeanStdFilter" / "state.pkl"
    with path.open("rb") as f:
        state = pickle.load(f)
    agent = next(iter(state.values()))
    rs = RunningStat.from_state(agent["running_stats"][0])
    return {"mean": np.asarray(rs.mean, np.float32), "std": np.asarray(rs.std, np.float32),
            "clip": float(agent["clip_by_value"]), "count": int(rs.num_pushes)}


def load_module(checkpoint: str | pathlib.Path):
    from ray.rllib.core.rl_module.rl_module import RLModule
    path = pathlib.Path(checkpoint) / "learner_group" / "learner" / "rl_module" / "default_policy"
    return RLModule.from_checkpoint(path)


class DeployPolicy(nn.Module):
    """obs [B, 26] float32 -> action [B, 6] float32."""

    def __init__(self, module, stats: dict, action_limit: float = 15.0):
        super().__init__()
        self.encoder = copy.deepcopy(module.encoder.actor_encoder).float().eval()
        self.pi = copy.deepcopy(module.pi).float().eval()
        self.register_buffer("mean", torch.as_tensor(stats["mean"]))
        self.register_buffer("std", torch.as_tensor(stats["std"]))
        self.clip = float(stats["clip"])
        self.action_limit = float(action_limit)
        self.act_dim = int(self.pi.net.mlp[-1].out_features) // 2

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.mean) / (self.std + SMALL_NUMBER), -self.clip, self.clip)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.encoder.net(self.normalize(obs))
        return torch.clamp(self.pi(h)[:, : self.act_dim], -self.action_limit, self.action_limit)


def load_deploy_policy(checkpoint: str | pathlib.Path, action_limit: float = 15.0) -> DeployPolicy:
    return DeployPolicy(load_module(checkpoint), filter_stats(checkpoint), action_limit)


def check_against_rllib(checkpoint: str | pathlib.Path, n: int = 256, seed: int = 0) -> float:
    """Max abs difference between DeployPolicy and RLModule.forward_inference (Gaussian mean) on random input."""
    from ray.rllib.core.columns import Columns
    module = load_module(checkpoint)
    policy = DeployPolicy(module, filter_stats(checkpoint), action_limit=1e9)
    obs = torch.as_tensor(np.random.default_rng(seed).normal(0, 1, (n, policy.mean.numel())).astype(np.float32))
    obs = obs * (policy.std + 1e-3) + policy.mean
    with torch.no_grad():
        ref = module.forward_inference({Columns.OBS: policy.normalize(obs)})[Columns.ACTION_DIST_INPUTS]
        ours = policy(obs)
    return float((ours - ref[:, : policy.act_dim]).abs().max())
