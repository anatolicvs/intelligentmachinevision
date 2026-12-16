"""Shared helpers: load the upstream policy and dataset, the chunked open-loop protocol, statistics, JSON output."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from vla.gr00t_n1 import pins


def load_policy(model_path: str | Path | None = None, denoising_steps: int = pins.DENOISING_STEPS_DEFAULT,
                device: str = "cuda"):
    """Upstream Gr00tPolicy with the gr1_arms_only data config, as scripts/eval_policy.py:87-97 builds it."""
    from gr00t.experiment.data_config import DATA_CONFIG_MAP
    from gr00t.model.policy import Gr00tPolicy

    cfg = DATA_CONFIG_MAP[pins.DATA_CONFIG]
    return Gr00tPolicy(
        model_path=str(model_path or pins.model_dir()),
        modality_config=cfg.modality_config(),
        modality_transform=cfg.transform(),
        embodiment_tag=pins.EMBODIMENT_TAG,
        denoising_steps=denoising_steps,
        device=device,
    )


def load_dataset(path: str | Path, policy=None):
    """Upstream LeRobotSingleDataset without transforms, as scripts/eval_policy.py:109-116 builds it."""
    from gr00t.data.dataset import LeRobotSingleDataset
    from gr00t.experiment.data_config import DATA_CONFIG_MAP

    modality = policy.get_modality_config() if policy is not None else DATA_CONFIG_MAP[pins.DATA_CONFIG].modality_config()
    return LeRobotSingleDataset(dataset_path=str(path), modality_configs=modality, video_backend="decord",
                                video_backend_kwargs=None, transforms=None, embodiment_tag=pins.EMBODIMENT_TAG)


def episode_ids(dataset) -> list[int]:
    return [int(i) for i in dataset.trajectory_ids]


def episode_length(dataset, traj_id: int) -> int:
    return int(dataset.trajectory_lengths[dataset.get_trajectory_index(traj_id)])


def batch_obs(dp: dict, n: int) -> dict:
    """n copies of one observation on a new batch axis: the batched input of Gr00tPolicy.get_action (policy.py:144-182).

    All rows hold the same prompt, so the tokenizer adds no padding. This matters: the DiT ignores the padding
    mask (cross_attention_dit.py:283-288), so rows with prompts of different length would change each other.
    """
    out = {}
    for k, v in dp.items():
        if isinstance(v, np.ndarray):
            out[k] = np.repeat(v[None], n, axis=0)
        elif isinstance(v, (list, tuple)):
            out[k] = [v[0]] * n
        else:
            out[k] = v
    return out


def chunked_rollout(policy, dataset, traj_id: int, steps: int | None = None, horizon: int = pins.ACTION_HORIZON,
                    groups=pins.ACTION_GROUPS, instruction: str | None = None, n_samples: int | None = None,
                    cache: dict | None = None) -> dict:
    """Open-loop chunked prediction of one episode, the protocol of upstream gr00t/utils/eval.py:50-81.

    At each step t with t % horizon == 0 the policy predicts a chunk of `horizon` actions from the recorded
    observation of step t. Prediction j of the chunk is compared with the recorded action of step t + j.
    Upstream reads the recorded action of every step with get_step_data(t)["action.k"][0]. The action of step
    t + j equals get_step_data(t)["action.k"][j] (delta indices 0..15, gr00t/experiment/data_config.py:65),
    so one read per chunk gives the same values.

    instruction: None keeps the recorded instruction; a string replaces it at every inference step.
    n_samples:   None calls the policy with one observation, as upstream does. An integer n calls it with a batch
                 of n copies of the observation, so one call gives n chunks from n different noise samples.
    cache:       a dict that keeps the decoded observations of this episode for the next call (other K or mode).
    Returns gt (group -> array (steps, dims)), pred (group -> (steps, dims), or (n, steps, dims) for n_samples),
    and the time of each policy call.
    """
    length = episode_length(dataset, traj_id)
    steps = length if steps is None else min(steps, length)
    gt = {g: [] for g in groups}
    pred = {g: [] for g in groups}
    call_s = []
    for t0 in range(0, steps, horizon):
        if cache is not None and (traj_id, t0) in cache:
            dp = cache[(traj_id, t0)]
        else:
            dp = dataset.get_step_data(traj_id, t0)
            if cache is not None:
                cache[(traj_id, t0)] = dp
        obs = dict(dp)
        if instruction is not None:
            obs[pins.LANGUAGE_KEY] = [instruction]
        if n_samples is not None:
            obs = batch_obs(obs, n_samples)
        t_start = time.perf_counter()
        chunk = policy.get_action(obs)
        call_s.append(time.perf_counter() - t_start)
        n = min(horizon, steps - t0)
        for g in groups:
            gt[g].append(np.asarray(dp[f"action.{g}"][:n], dtype=np.float64))
            p = np.asarray(chunk[f"action.{g}"], dtype=np.float64)
            pred[g].append(p[:, :n] if n_samples is not None else np.atleast_2d(p)[:n])
    axis = 1 if n_samples is not None else 0
    return {"gt": {g: np.concatenate(v) for g, v in gt.items()},
            "pred": {g: np.concatenate(v, axis=axis) for g, v in pred.items()},
            "call_s": call_s, "steps": steps, "n_samples": n_samples}


def group_mse(rollout: dict) -> dict | list[dict]:
    """Unnormalized MSE of each action group and of all groups together (mean over steps and dimensions),
    the metric of upstream gr00t/utils/eval.py:85. For a batched rollout: one dict for each noise sample."""
    if rollout.get("n_samples") is not None:
        return [group_mse({"gt": rollout["gt"], "pred": {g: v[s] for g, v in rollout["pred"].items()}})
                for s in range(rollout["n_samples"])]
    out = {g: float(np.mean((rollout["gt"][g] - rollout["pred"][g]) ** 2)) for g in rollout["gt"]}
    gt_all = np.concatenate([rollout["gt"][g] for g in rollout["gt"]], axis=1)
    pred_all = np.concatenate([rollout["pred"][g] for g in rollout["gt"]], axis=1)
    out["all"] = float(np.mean((gt_all - pred_all) ** 2))
    return out


def seed_all(seed: int) -> None:
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def bootstrap_mean_ci(x, n_boot: int = 10000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and percentile bootstrap interval of the mean of x."""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(x.mean()), float(lo), float(hi)


def cluster_bootstrap_ci(values: np.ndarray, n_boot: int = 10000, seed: int = 0,
                         level: float = 0.95) -> tuple[float, float, float]:
    """values: array (episodes, noise samples). Resamples episodes (the clusters); each episode counts with the mean
    of its noise samples."""
    values = np.asarray(values, dtype=np.float64)
    per_episode = values.mean(axis=1)
    return bootstrap_mean_ci(per_episode, n_boot=n_boot, seed=seed, level=level)


def env_info() -> dict:
    import torch

    info = {"python": platform.python_version(), "torch": torch.__version__,
            "slurm_job": os.environ.get("SLURM_JOB_ID")}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    return info


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)
