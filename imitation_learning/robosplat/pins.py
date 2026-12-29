"""Pins of the RoboSplat lesson (ours): paths, the task, the cameras, the edits and the evaluation protocol.

Every number of the protocol is fixed here before any policy result exists. Change a pin only together with a
new run of the whole pipeline. This module imports only the standard library, so both environments read it.
"""

from __future__ import annotations

import math
import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent

# Data folder: captures, splats, demonstrations, checkpoints, evaluation records.
ROOT = pathlib.Path(os.environ.get("ROBOSPLAT_ROOT")
                    or pathlib.Path(os.environ.get("IMV_DATA") or pathlib.Path.home() / "imv_data") / "robosplat")
# The SO-101 expert and the MuJoCo Playground environment come from the Nemotron-VLA lesson (read only).
NVLA = pathlib.Path(os.environ.get("NEMOTRON_VLA_ROOT")
                    or pathlib.Path(os.environ.get("IMV_DATA") or pathlib.Path.home() / "imv_data") / "nemotron_vla")
EXPERT = NVLA / "expert" / "seed0" / "model_999.pt"   # PPO, rsl_rl, 1000 iterations (vla/nemotron_vla README)

UPSTREAM_COMMIT = "372c9c735555ea79ffab1361afd4ca20f4ff1105"  # third_party/RoboSplat

# ---- The "real world": SO101PickCube of MuJoCo Playground in CPU MuJoCo ------------------------------------
ENV = "SO101PickCube"
BUILD_SEED = 0                      # seeds the startup domain randomization: one fixed robot and cube size
GOAL = (0.25, 0.09, 0.15)           # m, world frame; fixed, the cameras do not show it
SUCCESS_RADIUS = 0.05               # m: cube centre to GOAL at the last step
CONTROL_DT = 0.02                   # s (50 Hz), checked against the environment in world.py
DEMO_STEPS = 250                    # 5 s for every demonstration (expert and generated)
EVAL_STEPS = 300                    # 6 s for every evaluation episode
# ctrl = HOVER + action_scale * action. `collect.py meta` measures the scale and checks HOVER. Joints in this order:
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
HOVER = (-0.192, -0.262, 0.253, 1.13, 0.0793, 0.80)
RESET_PERTURBATION = 0.1            # rad, uniform, on every joint at reset (Playground reset_joints)
# Cube start poses: the range of the Playground resetter (x, y in m; yaw in rad).
CUBE_X = (0.20, 0.35)
CUBE_Y = (-0.10, 0.10)
CUBE_YAW = (-math.pi, math.pi)
SOURCE_CUBE = (0.275, 0.0, 0.0)     # the pose of the one source demonstration
SOURCE_SEED = 7                     # torch seed of its reset (joint perturbation, control delay)

# MuJoCo's default headlight moves with the camera, so the floor shading changes with the view. A real camera
# carries no lamp, and 3DGS assumes static light: the world turns the headlight off (2 fixed scene lights stay).
# ROBOSPLAT_HEADLIGHT=1 turns it on, for the ablation of the splat-to-MuJoCo gap only.
HEADLIGHT = os.environ.get("ROBOSPLAT_HEADLIGHT", "0") == "1"

# ---- Cameras: two static look-at cameras, MuJoCo free-camera convention (degrees; elevation < 0 looks down) ----
FOVY = 45.0
IMAGE = 128                         # policy images, as in the paper (Tab. 4: 128 x 128)
CAMERAS = {
    "side": {"lookat": (0.22, 0.0, 0.06), "distance": 0.60, "azimuth": 90.0, "elevation": -35.0},
    "front": {"lookat": (0.22, 0.0, 0.06), "distance": 0.60, "azimuth": 180.0, "elevation": -35.0},
}

# ---- Reconstruction captures (MuJoCo renders with depth and segmentation) -----------------------------------
CAPTURE_SIZE = 256
CAPTURE_SCENE_VIEWS = 240           # robot at HOVER with the gripper open, floor, no cube
CAPTURE_CUBE_VIEWS = 120            # the cube alone, other geoms hidden
CAPTURE_SEED = 11
CAPTURE_HOLDOUT_EVERY = 8           # every 8th view is a test view of the splat

# ---- Demonstration generation (RoboSplat Sec. IV-B, our SO-101 version) -------------------------------------
N_DEMOS = 200                       # generated and real, for the main comparison
SCALING_N = (25, 100, 400)          # extra data sizes for the scaling curve (cube-pose axis only)
GEN_SEED = 100                      # cube poses and edits of the generated demonstrations
REAL_SEED = 200                     # cube poses of the real (expert) demonstrations
PREGRASP_HEIGHT = 0.04              # m above the grasp pose
LIFT_HEIGHT = 0.05                  # m straight up after the grasp
IK_POS_TOL = 0.004                  # m: a key pose with a larger IK residual rejects the demonstration
GEN_ATTEMPTS = 480                  # cube poses tried; the first SCALING_N[-1] with IK inside IK_POS_TOL are kept
FAR_CUBE = (-0.35, 0.45, 0.0)       # cube parking pose for the robot-only run (out of reach and out of view)
# Segment lengths of a generated demonstration (control steps). The expert needs about 31 steps from start to goal,
# but it leads its targets; the position servos lag a plain target path by about 5 steps (0.1 s), so the plan waits
# (SETTLE) at the grasp before it closes. The gripper servo is slower: the close command ramps in CLOSE_RAMP steps
# and the jaws need about 16 steps to reach the cube, so the lift starts after CLOSE steps.
APPROACH_STEPS, DESCEND_STEPS, SETTLE_STEPS, CLOSE_STEPS, LIFT_STEPS, TRANSPORT_STEPS = 18, 10, 5, 20, 10, 20
CLOSE_RAMP = 6
# Edits, sampled for each frame as RoboSplat does (generate_demo.py:158-163):
LIGHT_SCALE = (0.3, 1.8)            # per colour channel, shared by all Gaussians (paper App. C, Eq. lighting)
LIGHT_OFFSET = (-0.3, 0.3)
LIGHT_NOISE_STD = 0.1               # per Gaussian and channel
CAM_JITTER = {"lookat": 0.04, "distance": 0.12, "azimuth": 25.0, "elevation": 8.0}  # uniform +- around CAMERAS
TABLE_PLANE = {"x": (-1.5, 1.5), "y": (-1.6, 1.6), "spacing": 0.008}               # textured Gaussian plane
TABLE_BANK = 64                     # training textures (textures.py, GEN_SEED); each edited frame takes one
# Upstream applies every chosen edit to every frame (generate_demo.py:148-163). Here each frame takes each edit with
# this probability, so the unedited look stays in the data of the one policy that sees all edits (gen_full).
EDIT_PROB = 0.5

# ---- Policy and training ----------------------------------------------------------------------------------
CHUNK = 10                          # actions predicted at once (paper App. D: 10)
TRAIN = {"steps": 20000, "batch": 256, "lr": 3e-4, "weight_decay": 1e-4, "warmup": 500}
TRAIN_SEEDS = (0, 1, 2)
ENSEMBLE_M = 0.01                   # temporal ensembling weight exp(-m * i), as in ACT
SOURCES = ("one_2d", "gen_pose", "gen_full", "real", "real_2d", "mix")

# ---- Evaluation protocol (fixed before results) -------------------------------------------------------------
EVAL_SEED = 10_000
EVAL_EPISODES = 50                  # for each policy and axis
AXES = ("pose", "camera", "lighting", "table", "shape")
EVAL_CAM_JITTER = {"lookat": 0.03, "distance": 0.10, "azimuth": 20.0, "elevation": 6.0}
# Lighting conditions in MuJoCo (the paper uses 5 real conditions, App. F): each episode takes one, in turn.
LIGHTING = ("dark", "bright", "green", "yellow", "flashing")
FLASH_STEPS = 6                     # red and blue alternate every 6 steps (about 4 Hz, as the paper's flashing light)
TABLE_TEXTURES = 5                  # held-out floor textures in MuJoCo (eval seed), one per episode in turn
NEW_SHAPE = "cylinder"              # same colour, radius = cube half-size, half-height = cube half-size


def path(*parts: str) -> pathlib.Path:
    """A path in the data folder."""
    return ROOT.joinpath(*parts)
