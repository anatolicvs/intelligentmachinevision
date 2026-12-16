"""Pins of the GR00T N1 lesson: upstream commit, model and dataset revisions, splits, seeds, paths."""

from __future__ import annotations

import os
from pathlib import Path

# NVIDIA/Isaac-GR00T, tag n1-release.
UPSTREAM_URL = "https://github.com/NVIDIA/Isaac-GR00T.git"
UPSTREAM_TAG = "n1-release"
UPSTREAM_COMMIT = "755876a9afdb41ca6eb6383b36f4a0adb085c73f"

# nvidia/GR00T-N1-2B on the Hugging Face Hub. License: NVIDIA OneWay Noncommercial (model card).
MODEL_REPO = "nvidia/GR00T-N1-2B"
MODEL_REVISION = "fc879581ca32f4f6d6e02cf0cc80452f6b0c3873"
MODEL_FILES = ("config.json", "experiment_cfg/metadata.json", "model.safetensors", "LICENSE")

# nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim, folder gr1_arms_only.CanSort. License: CC BY 4.0 (dataset card).
DATASET_REPO = "nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim"
DATASET_REVISION = "ea7ac0b68f87da62f1e726771bba0fe74300802f"
DATASET_SUBDIR = "gr1_arms_only.CanSort"

# The demo data of the upstream repository (5 GR-1 episodes, one object each).
DEMO_SUBDIR = "demo_data/robot_sim.PickNPlace"

# GR-1 arms-only setup of the upstream scripts: data config, embodiment tag, action groups.
DATA_CONFIG = "gr1_arms_only"
EMBODIMENT_TAG = "gr1"
ACTION_GROUPS = ("left_arm", "right_arm", "left_hand", "right_hand")
LANGUAGE_KEY = "annotation.human.action.task_description"
ACTION_HORIZON = 16
DENOISING_STEPS_DEFAULT = 4

# Post-training split of CanSort. The episodes are sorted by index; the first TRAIN_EPISODES with a video train,
# the last HELDOUT_EPISODES with a video are held out. The two sets do not overlap.
TRAIN_EPISODES = 100
HELDOUT_EPISODES = 50

# Seeds.
NOISE_SEED = 0
FINETUNE_SEEDS = (0, 1, 2, 3)


def root() -> Path:
    """Data folder of the lesson: $GR00T_N1_ROOT, else $IMV_DATA/gr00t_n1, else ~/imv_data/gr00t_n1."""
    if os.environ.get("GR00T_N1_ROOT"):
        return Path(os.environ["GR00T_N1_ROOT"])
    return Path(os.environ.get("IMV_DATA", str(Path.home() / "imv_data"))) / "gr00t_n1"


def upstream_dir() -> Path:
    return root() / "Isaac-GR00T"


def model_dir() -> Path:
    return root() / "models" / "GR00T-N1-2B"


def demo_dir() -> Path:
    return upstream_dir() / DEMO_SUBDIR


def cansort_dir() -> Path:
    return root() / "data" / DATASET_SUBDIR


def split_dir(name: str) -> Path:
    return root() / "data" / f"cansort_{name}"


def portable(text: str) -> str:
    """A path or argument as results store it: the data folder as $GR00T_N1_ROOT, the TensorBoard folder as
    $TENSORBOARD_ROOT, so that no result file holds a path of the machine that wrote it."""
    for var, base in (("TENSORBOARD_ROOT", os.environ.get("TENSORBOARD_ROOT")), ("GR00T_N1_ROOT", str(root()))):
        if base and str(text).startswith(base.rstrip("/")):
            return f"${var}" + str(text)[len(base.rstrip("/")):]
    return str(text)
