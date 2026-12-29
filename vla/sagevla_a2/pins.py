"""Pins of the SageVLA-A2 lesson (ours): each external input with its version, its hash and its license.

Upstream code and weights carry CC BY-NC-SA 4.0. No line of upstream code lives in this folder.
install_env.sh exports the pinned commit of the upstream clone with `git archive` into the data folder; the
lesson imports it from there at run time. Change a pin only together with a new run of the pipeline.
"""

from __future__ import annotations

import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent

# The data folder: environment, upstream source copy, Hugging Face cache, data sets, runs.
ROOT = pathlib.Path(os.environ.get("SAGEVLA_A2_ROOT")
                    or pathlib.Path(os.environ.get("IMV_DATA") or pathlib.Path.home() / "imv_data") / "sagevla_a2")

# Upstream: https://github.com/Sage-PhysicalAI/SageVLA-A-series (CC BY-NC-SA 4.0, Shanghai AI Laboratory).
UPSTREAM_URL = "https://github.com/Sage-PhysicalAI/SageVLA-A-series"
UPSTREAM_DIR = REPO / "third_party" / "SageVLA-A-series"
UPSTREAM_COMMIT = "f52d2252f9daecb7a12054e3e3bcc994267addbd"
UPSTREAM_SRC = ROOT / "src"          # git archive of UPSTREAM_COMMIT plus our robot schema

# Hugging Face repositories at fixed revisions, all files. None has a gate. License from the model card (cardData).
# All files: huggingface_hub 1.33 refuses an incomplete cached snapshot offline (IncompleteSnapshotError).
HF = {
    "base": {"repo": "InternRobotics/SageVLA-A2-base", "revision": "de8f3625c0e65c2b8a9601bf6b0e59df76b60f7a",
             "license": "cc-by-nc-sa-4.0"},
    "qwen": {"repo": "Qwen/Qwen3.5-4B", "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
             "license": "apache-2.0"},
    "fast": {"repo": "physical-intelligence/fast", "revision": "ec4d7aa71691cac0b8bed6942be45684db2110f4", "license": "apache-2.0"},
    "ibq": {"repo": "TencentARC/IBQ-Tokenizer-16384-Pretrain", "revision": "b7925ca215cd7aaa2f401751ff4e1aa3befc1376", "license": "apache-2.0"},
}
HF_HOME = ROOT / "hf_home"
LEROBOT_HOME = ROOT / "lerobot"      # HF_LEROBOT_HOME: data sets and stats, as upstream expects

# ---- Our task: the SO-101 pick-cube scene of vla/nemotron_vla (read only; we import it). -----------------
# The robot schema maps our 6 joints onto the 32-dim layout of SageVLA-A2: 5 arm joints (delta) + gripper (absolute).
ROBOT_TYPE = "so101_mujoco"
DATASET_REPO_ID = "v30/so101_pick_lr"
CAMERAS = {"side": "image0", "wrist_cam": "image1"}   # image0 is the head view: the history clip reads it
FPS = 50                                               # control rate of the scene (0.02 s)
# Action of the scene: ctrl = a * scale + HOVER (Playground so101 task.py, lines 124 to 135). We train on the
# joint target relative to HOVER, clipped to the actuator range, in the same units as the state.
HOVER = (-0.192, -0.262, 0.253, 1.13, 0.0793, 0.80)
CTRL_RANGE = ((-1.91986, 1.91986), (-1.74533, 1.74533), (-1.69, 1.69), (-1.65806, 1.65806),
              (-2.74385, 2.84121), (-0.17453, 1.74533))
STIFFNESS = (251.5896, 265.0958, 243.9844, 223.2804, 218.4066, 223.3508)
FORCERANGE = 30 * 9.81 / 100
ACTION_SCALE = tuple([12.5 * FORCERANGE / s for s in STIFFNESS[:5]] + [25.0 * FORCERANGE / STIFFNESS[5]])
ACTION_MODE = "delta"                 # as the tutorial and the base checkpoint (README.md, model table)
CHUNK = 50

# ---- Fine-tuning settings (launch/sagevla_a2_finetune.sh with our changes; README section 7). -----------
# batch_size: per GPU, as upstream; the `probe` stage replaces it with the batch size of batch_probe that gives the
# most samples/s at or under memory_cap of the GPU memory. steps = samples / (batch size x GPUs), rounded up;
# warmup = warmup_fraction x steps (upstream: 1000 of 30000 steps).
TRAIN = {"batch_size": 8, "batch_probe": (8, 16, 24, 32), "probe_steps": 12, "memory_cap": 0.80,
         "samples": 192_000, "warmup_fraction": 0.075, "gpus": 4, "lr": 5e-5, "decay_lr": 5e-6, "seed": 42,
         "log_freq": 25, "attn_implementation": "sdpa"}
DEMOS_PER_GOAL = 300      # training demonstrations of each goal (episodes 0 to 599 of the plan of collect.py)
HELDOUT_PER_GOAL = 5      # held-out episodes of each goal for the open-loop check (episodes 600 to 609)
EVAL_SERVERS_PER_GPU = 4  # policy servers of each model on each GPU in the closed-loop evaluation

# ---- Evaluation: the protocol of vla/nemotron_vla section 10 (pins.SO101_* there) ------------------------
EXECUTE_STEPS = 25                     # actions of each 50-step chunk that the arm executes before a new chunk
REASONING_MODES = ("none", "text")
