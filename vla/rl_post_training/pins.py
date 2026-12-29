"""Pins of the RL post-training lesson (ours): data folder, versions, seeds and the settings of every run.

The lesson fine-tunes the trainable head of the Nemotron-VLA (vla/nemotron_vla) with reinforcement learning in
the SO-101 scene of that lesson. RADIO and the stored Nemotron text vectors stay frozen.
"""

from __future__ import annotations

import os
import pathlib

from vla.nemotron_vla import pins as nv

REPO = nv.REPO
HERE = pathlib.Path(__file__).resolve().parent

# The data folder of this lesson: the two Ray overlay venvs (install_env.sh) and the runs.
ROOT = pathlib.Path(os.environ.get("RL_POST_TRAINING_ROOT") or nv.ROOT / "rl_post_training")
NVLA_RUN = pathlib.Path(os.environ.get("NVLA_RUN") or nv.ROOT / "runs" / "main")

RAY_VERSION = "2.61.0"
PROMETHEUS_CLIENT_VERSION = "0.26.0"

# The start checkpoint and the two references. The start is so101_state (22/40, side at chance), not the
# centered variant (40/40 with the training instructions): a policy that succeeds in every rollout gives
# every group the same rewards, so the group-normalized advantages are zero and RL has nothing to learn.
START_CHECKPOINT = "so101_state"
REFERENCE_CHECKPOINTS = ("so101_state", "so101_state_centered")
EXPERT_CHECKPOINT = "expert/seed0/model_999.pt"        # relative to nv.ROOT

# ---- The policy of RL: the DDPM chain of the upstream head with a floor on each step's noise ---------------
# DPPO (Ren et al. 2024, arXiv 2409.00588) treats each denoising step as a Gaussian action. Its defaults
# min_sampling_denoising_std = min_logprob_denoising_std = 0.1 (model/diffusion/diffusion_vpg.py) are ours too.
# Units: the normalized action (training mean 0, standard deviation 1 for each joint).
SIGMA_MIN = 0.1

# ---- Rewards (binary, at the last step of a 300-step episode, as the deploy protocol judges success) -----
LIFT_HEIGHT = 0.05            # m: r_lift = 1 when the cube centre is above this height (on the table: 0.012 m)
REWARD_NAMES = ("lift", "side", "place")

# ---- Episodes ------------------------------------------------------------------------------------------
EPISODE_SECONDS = nv.SO101_EVAL_SECONDS        # 300 control steps, as the deploy protocol
TRAIN_SEED = 100_000          # reset seeds of RL: 100000 + n. Collection uses 0..99, evaluation 10000..10039
TRAIN_GOALS = tuple(nv.SO101_GOALS)
TRAIN_TEXTS = nv.SO101_INSTRUCTIONS            # RL never sees the paraphrases: they stay a held-out test

# ---- Algorithm settings (one set for GRPO and GDPO) ---------------------------------------------------
RL = {
    "group_size": 8,          # G rollouts from the same reset seed and goal
    "groups_per_batch": 4,    # one update uses 4 groups = 32 episodes = 9,600 env steps
    "iterations": 200,
    "lr": 3e-5,               # Adam on the 3.37 M head weights
    "epochs": 4,              # passes over one batch
    "minibatches": 8,
    "clip": 0.1,              # PPO clip of the last denoising step; earlier steps get less (DPPO schedule)
    "clip_base": 1e-3,        # DPPO clip_ploss_coef_base
    "clip_rate": 3.0,         # DPPO clip_ploss_coef_rate
    "is_clip": 1.0,           # truncation of the importance weight pi_prox / mu (V-trace rho-bar = 1)
    "target_kl": 0.05,        # stop the epochs of one update when the mean KL of the batch exceeds this
    "grad_clip": 1.0,
    "max_lag": 1,             # async: collection may run at most 1 batch ahead of the learner
    "adv_eps": 1e-4,          # epsilon of the group and batch standard deviations (TRL GRPO and GDPO code)
}

# ---- Actors ------------------------------------------------------------------------------------------
ACTORS = {
    "env_actors": 32,
    "max_batch": 64,          # dynamic batching: at most this many requests in one GPU call
    "max_wait_ms": 3.0,       # wait at most this long for more requests after the first one
    # RADIO in the rollouts: TF32 tensor cores, about 2 times faster than FP32 (precision.py, job 26184746).
    # precision.py also measures the feature and action difference; the deploy protocol stays FP32.
    "radio_precision": "tf32",
}


def path(*parts: str) -> pathlib.Path:
    return ROOT.joinpath(*parts)


def checkpoint(name: str) -> pathlib.Path:
    return NVLA_RUN / "ckpt" / f"{name}.pt"

# ---- Publication ---------------------------------------------------------------------------------------
HUB_REPO = "anatolicvs/so101-nemotron-vla-grpo"   # Hugging Face model repository of the post-trained head
HUB_RUN = "grpo_s0"          # the run of the Kaggle notebook and of stage_hub.py, fixed before the results
