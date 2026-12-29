"""Pinned sources, revisions and checksums of the FLUX 3 Action lesson.

Each value comes from the Hub API, the model package (manifest.json, config.json) or the flux-action
repository at FLUX_ACTION_COMMIT. Large files live under ROOT, never in the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("FLUX3_ACTION_ROOT") or Path(os.environ.get("IMV_DATA", "~/imv_data")) / "flux3_action")
ROOT = ROOT.expanduser()
# Local copies of the DROID repository at DROID_REVISION and of the base files (VAE, text encoder).
# A job can point these at a copy in node memory: many processes then load the weights in parallel.
HUB_DIR = Path(os.environ.get("FLUX3_HUB_DIR") or ROOT / "hub" / "droid")
BASE_DIR = Path(os.environ.get("FLUX3_BASE_DIR") or ROOT / "hub" / "base")
RUNS_DIR = ROOT / "runs"

# black-forest-labs/flux-3-action-droid: FLUX Kommunity License, gated. Never in the repository.
DROID_REPO = "black-forest-labs/flux-3-action-droid"
DROID_REVISION = "7305ef6d95de95ca4100c2e117c23ce580307335"
# The DROID config.json loads the video VAE and the Qwen3-VL text encoder from this base revision.
BASE_REPO = "black-forest-labs/flux-3-action-base"
BASE_REVISION = "62878e2925e59b7a89ec14463ce89932624c490d"
BASE_FILES = ("video_vae.safetensors", "text_encoder/*")

# Packages of the DROID repository. sha256 values are those of each package's manifest.json.
VARIANTS = {
    "root": {"subfolder": "", "loader": "lerobot", "precision": "bf16", "steps": 4, "guidance": (4.0, 1.0),
             "sha256": "951be04674795b70e9e98d2a85c83c92503a7b6f6c31fd6fd94bc12527b19def"},
    "gd": {"subfolder": "variants/gd", "loader": "lerobot", "precision": "bf16", "steps": 4, "guidance": (1.0, 1.0),
           "sha256": "3008582d8efde46d3722f254e680f91ca6aaaec26e2db96f2769e7f6e8464a56"},
    "sd": {"subfolder": "variants/sd", "loader": "lerobot", "precision": "bf16", "steps": 1, "guidance": (1.0, 1.0),
           "sha256": "8a143e95ff5465f2aa99032eaa1bab7590eb9dbaedcc2c6926d432147033fa94"},
    "fp8r": {"subfolder": "variants/fp8r", "loader": "native", "precision": "fp8r", "steps": 4,
             "guidance": (4.0, 1.0),
             "sha256": "96dd21e77a66db053c197c8b081358542b4a87eb0a1df210f8fb8d39cbce6732"},
}
# Number of BF16 parameters of the root model.safetensors (Hub API, safetensors metadata).
ROOT_BF16_PARAMETERS = 6_947_058_944

# Native loader and its NATTEN wheel (flux-action docs/setup.md at FLUX_ACTION_COMMIT, lines 17 and 30).
FLUX_ACTION_REPO = "https://github.com/black-forest-labs/flux-action"
FLUX_ACTION_COMMIT = "aea7863fbbbda1e282fa7bde2054e290bf09b3f8"
NATTEN_SPEC = "natten==0.21.6+torch2100cu128"

# The DROID contract (model card; config.json of the root package).
CAMERA_KEYS = (
    "observation.images.wrist_image_left",
    "observation.images.exterior_image_1_left",
    "observation.images.exterior_image_2_left",
)
CAMERA_HW = (360, 640)
CANVAS_HW = (544, 736)
STATE_DIM = 8  # 7 joint positions in rad, gripper closed fraction
CHUNK = 32
FPS = 15.0
SAMPLER = {"sampler": "cosmos_unipc", "num_inference_steps": 4, "sampler_shift": 5.0,
           "guidance_scale": 4.0, "guidance_scale_action": 1.0}

# Public DROID data in the DROID contract: Cosmos3-DROID (LeRobot v3, OpenMDW-1.1), success subset.
# The revisions, files and checksums are those of flux-action configs/droid/public_sample.lock.json.
DATASET_REPO = "nvidia/Cosmos3-DROID"
DATASET_REVISION = "5c11a20accb11497270a5247a7f1e66ad04c956c"
DATASET_FILES = {
    "success/meta/info.json": "bde3ee8b4c6a437ad530630bb8a6954ba9eafb80e3fdfc0e983252aeaff2d30a",
    "success/meta/tasks.parquet": "497e5b675bc75460fae7fc6e81d6689a7a1ce85b6cdd136e14616f4b72cf7f44",
    "success/meta/episodes/chunk-000/file-000.parquet":
        "34c4593b97aa4696580ef974b77c711395cec22ed22ae99ef70b2bf4101b9917",
    "success/data/chunk-000/file-000.parquet": "f1853148a9ccdef22f075167776340d46e9a05ddce3d8f73b3efde6ee0e64157",
    "success/videos/observation.image.wrist_image_left/chunk-000/file-000.mp4":
        "4ba025bedd6c73dc73bd67e7adff9bf757c5a066f758ced9675038a2842c1d07",
    "success/videos/observation.image.exterior_image_1_left/chunk-000/file-000.mp4":
        "b166618fe3c4599edccbfda885c78376eb670f4c9fbdd7153f848c24d9c21892",
    "success/videos/observation.image.exterior_image_2_left/chunk-000/file-000.mp4":
        "83d705aeac355a638aa174c21be36a8462e280edce11b28fa40d2eacaf35fc64",
}
# Cosmos3-DROID stream names -> the camera keys of the DROID package.
DATASET_CAMERAS = {
    "observation.image.wrist_image_left": CAMERA_KEYS[0],
    "observation.image.exterior_image_1_left": CAMERA_KEYS[1],
    "observation.image.exterior_image_2_left": CAMERA_KEYS[2],
}
DATA_DIR = ROOT / "data" / "cosmos3_droid"
# Keep ranges that remove idle frames, as flux-action uses them (a model repository without a license tag:
# downloaded at run time, never copied into the repository).
FILTER_REPO = "KarlP/droid"
FILTER_REVISION = "bcb840c3b496533e0adf548a54b51f2f00057837"
FILTER_FILE = "keep_ranges_1_0_1.json"
FILTER_SHA256 = "efee695f8228fe19d4f01767b95ab612084c499c8a59421c5f3d2c7ad5f3625e"
