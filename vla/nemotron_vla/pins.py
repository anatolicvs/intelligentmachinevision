"""Pins of the Nemotron-VLA lesson (ours): each external input with its version and its hash.

A run reads every model, code archive and simulator from these pins. fetch.py downloads them and checks
each hash. The GPU job then runs offline. Change a pin only together with a new run of the whole pipeline.
"""

from __future__ import annotations

import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent

# The data folder: environments, model files, data sets, features, checkpoints and run outputs.
ROOT = pathlib.Path(os.environ.get("NEMOTRON_VLA_ROOT")
                    or pathlib.Path(os.environ.get("IMV_DATA") or pathlib.Path.home() / "imv_data") / "nemotron_vla")

# Upstream lesson code (MIT): third_party/nemotron-vla. We import its model classes unchanged.
UPSTREAM_DIR = REPO / "third_party" / "nemotron-vla"
UPSTREAM_COMMIT = "2221539def699eb58134359aa0ecb7f653af7cce"

# MuJoCo Playground (Apache-2.0): third_party/mujoco_playground at the commit that this repository records.
# install_env.sh exports exactly this commit with `git archive` and installs its own uv.lock.
PLAYGROUND_COMMIT = "997cf26d0d3399417cd450a2c7af87ab7fea64f4"

# Vision encoder: RADIO v2.5-B. Code: NVlabs/RADIO (NVIDIA Source Code License: non-commercial use).
# Weights: Hugging Face nvidia/RADIO (no gate). The hub entry point loads a local checkpoint file.
RADIO_CODE = {"repo": "NVlabs/RADIO", "commit": "4ffaf15d0ff48197c194e306772bdb5fb92db230",
              # fetch.tree_digest of the extracted code: SHA-256 over paths and file hashes
              "tree_sha256": "dcf63827728c673c6b608d623d5c32f4adb2e5720a31e0050d0a4d935101e36f"}
RADIO_WEIGHTS = {
    "repo": "nvidia/RADIO",
    "revision": "10f0448935988a74dd59b4969ac520dbcd7db293",
    "file": "radio-v2.5-b_half.pth.tar",
    "sha256": "6bff4bd732d815136652d454598e8fe6c6f4e658716d5e6a697f0e6b60bd8a98",
    "size": 649011254,
}

# Text encoder: NVIDIA Nemotron Nano 9B v2 (NVIDIA Open Model License, no gate). transformers 5.27.0 has the
# NemotronH architecture natively, so the run loads no remote code and needs no mamba-ssm build.
NEMOTRON = {
    "repo": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
    "revision": "6533e8de2c68e4536bf7c411d7a3ce5734111476",
    "allow_patterns": ["config.json", "generation_config.json", "model.safetensors.index.json",
                       "model-0000*-of-00004.safetensors", "special_tokens_map.json",
                       "tokenizer.json", "tokenizer_config.json"],
    "sha256": {
        "model-00001-of-00004.safetensors": "fca4d01f61c81b279e8adfac2f947fe9518b9ed0b5a41a72199aa68b61666a23",
        "model-00002-of-00004.safetensors": "57cd13bbc8b1d3795ab9c1609c55b25ead2f88bbd9c2e9fd978e60a3a73f7981",
        "model-00003-of-00004.safetensors": "bb2ead0334c209dde90e8d0ce9ce5dac8a693626bf6d37614832cb678acb88db",
        "model-00004-of-00004.safetensors": "85d28ad854fdaa954b57c69779ca1c125347d34d1d2259aaa5790ca1ebd9fd95",
        "tokenizer.json": "3277c00fe5fb3963b3cb7c07b7f183722d2af4d775a4aea7cfb3684d7cccbc2f",
    },
}

# ---- Stage A: MetaWorld, as in the upstream notebook (cells 11, 21, 22, 27 and 28). -------------------------
METAWORLD_TASKS = {
    "button-press-v3": "press the button from the top",
    "door-open-v3": "open the door",
    "drawer-close-v3": "close the drawer",
    "faucet-open-v3": "open the faucet",
    "pick-place-v3": "pick up the object and place it at the goal",
    "push-v3": "push the object to the goal",
    "reach-v3": "reach to the target position",
    "window-open-v3": "open the window",
}
# The upstream notebook tries one instruction that is not in the training data.
METAWORLD_NOVEL = {"push-v3": "move the red block forward"}
METAWORLD_CAMERA = "corner2"
METAWORLD_COLLECT_SEED = 42          # the seed of the upstream collection and of its evaluation
METAWORLD_EPISODES = 30
METAWORLD_MAX_STEPS = 150
METAWORLD_EVAL_SEED = 1000           # ours: start states that the training data does not contain
METAWORLD_EVAL_EPISODES = 20

# ---- Stage B: SO-101 pick-cube in MuJoCo Playground, deployed in CPU MuJoCo. -------------------------------
# The goal of each episode comes only from the instruction: the cameras do not show the goal marker and the
# state does not contain the goal. +y is the left side of the robot base.
SO101_ENV = "SO101PickCube"
SO101_GOALS = {"left": (0.25, 0.09, 0.15), "right": (0.25, -0.09, 0.15)}
SO101_INSTRUCTIONS = {"left": "lift the cube and hold it on the left",
                      "right": "lift the cube and hold it on the right"}
SO101_PARAPHRASES = {"left": "pick up the block and move it to the left side",
                     "right": "pick up the block and move it to the right side"}
SO101_SUCCESS_RADIUS = 0.05          # m: the cube centre at the last step, from the named goal
SO101_COLLECT_SECONDS = 5.0          # 250 control steps at 50 Hz (sim.control_timestep = 0.02 s)
SO101_EVAL_SECONDS = 6.0             # 300 control steps
SO101_CAMERAS = ("side", "robot/wrist_cam")
SO101_IMAGE = 224
SO101_BUILD_SEED = 0               # seeds the domain randomization at startup (one fixed robot)
SO101_COLLECT_SEED = 0
SO101_COLLECT_EPISODES = 50          # for each goal
SO101_EVAL_SEED = 10_000
SO101_EVAL_EPISODES = 20             # for each goal and each instruction set
# The policy observation of the task (24 values, checked against MjData):
#   [0:6] joint positions, [6:12] joint velocities, [12:15] gripper -> cube, [15:18] cube -> goal,
#   [18:24] last action.
# The expert sees all 24. The VLA variants see slices of it, never the goal:
SO101_VARIANTS = {
    "vision": ((0, 12), (18, 24)),   # the cube position must come from the cameras
    "state": ((0, 15), (18, 24)),    # with gripper -> cube, as MetaWorld gives the object pose in its state
}
# The expert: PPO (rsl_rl) on SO101PickCube, 1000 iterations, seed 0, in the Playground environment above.
SO101_EXPERT_SEED = 0

# ---- Training: the values of the upstream notebook (cells 21 and 22). --------------------------------------
TRAIN = {"epochs": 80, "batch_size": 128, "lr": 3e-4, "weight_decay": 1e-5, "d_model": 256, "n_heads": 4,
         "diffusion_T": 20, "seed": 0, "grad_clip": 1.0}


def path(*parts: str) -> pathlib.Path:
    """A path in the data folder."""
    return ROOT.joinpath(*parts)
