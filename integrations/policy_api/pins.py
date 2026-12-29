# SPDX-License-Identifier: Apache-2.0
"""Pins of the policy API project (ours): data folder, videos, models, versions and fixed settings.

These are the settings that the modules share. The settings of one experiment stand in its module
(dl.py, engine.py, finetune.py, florence.py).
"""

from __future__ import annotations

import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]

# Large files (videos, frames, model weights, runs) live outside the repository.
ROOT = pathlib.Path(os.environ.get("POLICY_API_ROOT")
                    or pathlib.Path(os.environ.get("IMV_DATA") or pathlib.Path.home() / "imv_data") / "policy_api")
VENV = ROOT / "venv"
VIDEO_DIR = ROOT / "videos"
FRAME_DIR = pathlib.Path(os.environ.get("POLICY_API_FRAME_DIR") or ROOT / "frames")
MODEL_DIR = ROOT / "models"
RUN_DIR = ROOT / "runs"
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

# The two videos of the blog post "Announcing our API beta" (Physical Intelligence, 2026-10-13). They carry no
# license, so the code downloads them at run time and checks the SHA-256. No frame goes into the repository.
VIDEOS = {
    "loader": {
        "url": "https://website.pi-asset.com/api/actor-daytime-cropped.mp4",
        "sha256": "4d952970dcea3f11ee431c97439a78e67c3854324ac8d2a48a6975cfb8aeb367",
        "bytes": 15098982,
        "machine": "wheel_loader",
        "content": "A wheel loader scoops material from a pile and loads an articulated dump truck.",
    },
    "excavator": {
        "url": "https://website.pi-asset.com/api/actorlabs.mp4",
        "sha256": "bb4455c09990676a9527399fd05880cb952b578d6dc744b428ff9b98de58cf37",
        "bytes": 10043091,
        "machine": "excavator",
        "content": "A mini excavator moves soil from one pile to a second pile.",
    },
}

# Optional user-supplied site video (copyrighted on YouTube, never committed to git or downloaded by default):
# users fetch a local clip with yt-dlp into $POLICY_API_ROOT/videos/bulldozer.mp4 (or $IMV_SOURCES/pi_api_beta/)
# and pass it through a sources.json file (see sources.py).
EXTERNAL_SITE_VIDEO = {
    "name": "bulldozer",
    "youtube_id": "Qxo5OFgVT4M",
    "url": "https://www.youtube.com/watch?v=Qxo5OFgVT4M",
    "title": "Mighty Heavy Bulldozer Work Moving Earth Filling Lowland Area Dump Trucks Dumping Soil",
    "channel": "Earth Work KH",
    "machine": "bulldozer",
    "study_section": "00:00:30-00:01:30",
    "content": "A tracked bulldozer pushes freshly dumped soil piles to fill a lowland area while dump trucks operate nearby.",
}

# The work cycle of each machine, in order. The model picks one phase for each clip.
PHASES = {
    "wheel_loader": ("approach_pile", "scoop", "reverse", "approach_truck", "dump", "return"),
    "excavator": ("dig", "swing_loaded", "dump", "swing_back"),
    "bulldozer": ("approach_pile", "push", "spread", "reverse"),
}
# The objects of the answer. "dump" is the dump truck for the loader and the second pile for the excavator.
OBJECTS = ("pile", "dump", "bucket", "machine")

# Models. Each revision is a full commit of the Hugging Face Hub. All three have permissive licenses and no gate.
MODELS = {
    "teacher": {
        "repo": "Qwen/Qwen3.5-397B-A17B-FP8",
        "revision": "ea5b4f81096f3901c91dea97f81324302495781d",
        "license": "Apache-2.0",
        "gigabytes": 406.2,
        "role": "Auto-labels the frames. The largest open Qwen vision-language model that fits on 4 x H200 (FP8).",
    },
    "student": {
        "repo": "Qwen/Qwen3-VL-2B-Instruct",
        "revision": "89644892e4d85e24eaac8bacfd4f463576704203",
        "license": "Apache-2.0",
        "gigabytes": 4.27,
        "role": "The served policy model; LoRA fine-tune on the teacher labels.",
    },
    "florence": {
        "repo": "florence-community/Florence-2-large",
        "revision": "4271c66b88cdbc05735372ec13b2360108de5317",
        "license": "MIT",
        "gigabytes": 1.56,
        "role": "Baseline: the detector of the earlier prototype, in the native transformers port.",
    },
}

VERSIONS = {"vllm": "0.35.0", "ray": "2.61.0", "torch": "2.14.0", "transformers": "5.25.1", "peft": "0.22.0",
            "av": "19.0.2", "python": "3.12.16"}
# The jobs run in the vLLM release image with an overlay of the missing packages (install_overlay.sh). The uv
# environment of install_env.sh (VERSIONS above) is the second runtime; both hold the same vLLM and Ray.
CONTAINER = {"image": "docker://vllm/vllm-openai:v0.35.0-x86_64", "python": "3.14", "torch": "2.14.0+cu132",
             "overlay": "env/overlay.lock.txt"}

SAMPLE_FPS = 5.0          # frames of the data set for each second of video
CLIP_GAP_S = 1.0          # a clip is two frames: the frame at t - CLIP_GAP_S and the frame at t
TEACHER_SIZE = (1280, 720)
STUDENT_SIZE = (640, 360)
JPEG_QUALITY = 90
REPLAY_FPS = 30.0         # both videos play at 30 frames per second

# Coordinates of a box in an answer: integers in 0..1000 relative to the image width and height.
COORD_MAX = 1000

# Split of the frames into train and test by time. Each test block holds whole work cycles that the student
# never sees. Frames in the CLIP_GAP_S before a block form the split "gap", which neither training nor test
# uses, so the earlier frame of a test clip is never a train frame. The loader block starts at a shot cut (52.3 s).
TEST_BLOCKS = {
    "loader": ((52.3, 78.0),),
    "excavator": ((9.0, 18.1),),
}

# Validation for the fine-tuning study (dl.py): all train clips of these shots, so a validation clip never
# shares a shot with a training clip. Loader: shot 3 (40.3 to 52.3 s, before the test block). Excavator: the
# start of shot 1 (7.07 to 8.0 s); the rest of that shot lies behind the 1 s gap in the test block.
VAL_SHOTS = {"loader": (3,), "excavator": (1,)}

SEED = 0


def public_path(obj):
    """Replace local $IMV_DATA / $POLICY_API_ROOT / repo prefixes with portable placeholders for results JSON."""
    if isinstance(obj, pathlib.Path):
        obj = str(obj)
    if isinstance(obj, str):
        imv_data = os.environ.get("IMV_DATA")
        roots = []
        if imv_data:
            roots.append((str(pathlib.Path(imv_data).resolve()), "$IMV_DATA"))
            roots.append((imv_data.rstrip("/"), "$IMV_DATA"))
        roots.append((str(ROOT.resolve()), "$POLICY_API_ROOT"))
        roots.append((str(REPO.resolve()), "."))
        for prefix, repl in roots:
            if prefix and obj.startswith(prefix):
                return repl + obj[len(prefix):]
        return obj
    if isinstance(obj, list):
        return [public_path(x) for x in obj]
    if isinstance(obj, dict):
        return {k: public_path(v) for k, v in obj.items()}
    return obj
