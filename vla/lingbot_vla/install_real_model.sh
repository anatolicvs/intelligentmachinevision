#!/usr/bin/env bash
# Builds the environment for the real LingBot-VLA model, outside the repository, and downloads what one call needs.
# Run it one time on a machine with internet, from the repository root:
#
#   bash vla/lingbot_vla/install_real_model.sh
#
# What it writes, all under $LINGBOT_ROOT (default $IMV_DATA/lingbot_vla):
#   venv/                      uv environment, CPython 3.12, torch 2.8.0 (CUDA 12.8 wheels), transformers 4.51.3
#   uv_cache/                  package cache of uv (safe to delete)
#   hf_home/                   Hugging Face cache
#   checkpoints/lingbot-vla-4b-posttrain-robotwin/   config.json, lingbotvla_cli.yaml, model.safetensors (16.8 GB)
#   checkpoints/Qwen2.5-VL-3B-Instruct/              config and tokenizer files only, no weights
#   data/robotwin_lerobot_v30/ one public RoboTwin 2.0 task in LeRobot v3.0 format (50 episodes, 23 MB)
#
# Pins follow the upstream install.sh and setup.py (third_party/lingbot-vla). Upstream installs lerobot v0.4.2 first
# and then torch 2.8.0 over it. lerobot v0.4.2 declares torch<2.8, so a strict resolver refuses the pair.
# This script installs lerobot without its dependency list and adds the packages that the imported modules need.
# pyarrow 21 and newer need NumPy 2, and upstream pins NumPy 1.26.4: the script pins pyarrow below 21.
# The script accepts no license on your behalf. It stops if a Hugging Face repository is gated.
set -uo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
LINGBOT_ROOT=${LINGBOT_ROOT:-$IMV_DATA/lingbot_vla}
VENV=$LINGBOT_ROOT/venv
export UV_CACHE_DIR=$LINGBOT_ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$LINGBOT_ROOT/uv_python
export HF_HOME=$LINGBOT_ROOT/hf_home
export PYTHONNOUSERSITE=1
UV=(pixi exec uv)
mkdir -p "$LINGBOT_ROOT"/{checkpoints,data,logs} || exit 1

step() { echo "[install] $(date +%H:%M:%S) $*"; }

if [[ ! -x $VENV/bin/python ]]; then
    step "create the venv"
    "${UV[@]}" venv --python 3.12 "$VENV" || exit 1
fi
PY=$VENV/bin/python

step "torch 2.8.0 and the pins of upstream requirements.txt and setup.py"
"${UV[@]}" pip install --python "$PY" \
    "torch==2.8.0" "torchvision==0.23.0" "torchaudio==2.8.0" \
    "transformers==4.51.3" "numpy==1.26.4" "datasets==3.6.0" "torchcodec==0.6.0" \
    "tensorboard==2.16.2" "torchdata>=0.8.0,<1.0" "blobfile>=3.0.0" \
    msgpack websockets matplotlib numpydantic pytest ipdb einops safetensors pyyaml "pandas<2.4" "pyarrow>=15,<21" \
    "av>=15.0.0,<16.0.0" "draccus==0.10.0" "huggingface-hub[cli]>=0.34.2,<0.36.0" "accelerate>=1.10.0,<2.0.0" \
    "deepdiff>=7.0.1,<9.0.0" "termcolor>=2.4.0,<4.0.0" "jsonlines>=4.0.0,<5.0.0" "packaging>=24.2,<26.0" \
    "gymnasium>=1.1.1,<2.0.0" "imageio>=2.34.0,<3.0.0" "opencv-python-headless>=4.9.0,<4.13.0" \
    "diffusers>=0.27.2,<0.36.0" "pyserial>=3.5,<4.0" \
    qwen-vl-utils pillow || exit 1

step "lerobot v0.4.2 without its dependency list (see the header)"
"${UV[@]}" pip install --python "$PY" --no-deps \
    "lerobot @ https://github.com/huggingface/lerobot/archive/refs/tags/v0.4.2.tar.gz" || exit 1

step "flash-attn 2.8.3, the prebuilt wheel for torch 2.8, CUDA 12, CPython 3.12"
"${UV[@]}" pip install --python "$PY" --no-deps \
    "flash-attn @ https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" \
    || exit 1

step "freeze the environment"
"${UV[@]}" pip freeze --python "$PY" >"$LINGBOT_ROOT/venv_freeze.txt"

# Downloads. A gated repository stops the script: it accepts no license on your behalf.
gated() {  # gated KIND REPO: prints the gated field of the Hub API
    "$PY" - "$1" "$2" <<'EOF'
import json, sys, urllib.request
kind, repo = sys.argv[1], sys.argv[2]
with urllib.request.urlopen(f"https://huggingface.co/api/{kind}/{repo}") as r:
    print(json.load(r).get("gated"))
EOF
}
HF=$VENV/bin/huggingface-cli
for SPEC in "models robbyant/lingbot-vla-4b-posttrain-robotwin" "models Qwen/Qwen2.5-VL-3B-Instruct" \
            "datasets hxma/RoboTwin-LeRobot-v3.0"; do
    # shellcheck disable=SC2086
    set -- $SPEC
    G=$(gated "$1" "$2") || { echo "[install] cannot read the Hub entry of $2" >&2; exit 3; }
    if [[ $G != "False" ]]; then
        echo "[install] $2 is gated ($G). This script accepts no terms on your behalf." >&2
        exit 4
    fi
done
# A token is optional: all three repositories are public. Source it only when the file exists.
if [[ -f $HOME/.config/hf/token.env ]]; then set -a; . "$HOME/.config/hf/token.env"; set +a; fi

step "LingBot-VLA-4B, post-trained on RoboTwin 2.0 (16.8 GB)"
"$HF" download robbyant/lingbot-vla-4b-posttrain-robotwin --revision fb71a2c9749ccfedbb7290c2c3f0e5e7c7305c9e \
    --include "config.json" "lingbotvla_cli.yaml" "model.safetensors" "README.md" \
    --local-dir "$LINGBOT_ROOT/checkpoints/lingbot-vla-4b-posttrain-robotwin" || exit 1

step "Qwen2.5-VL-3B-Instruct: config and tokenizer only (the LingBot file holds all weights)"
"$HF" download Qwen/Qwen2.5-VL-3B-Instruct --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 \
    --include "config.json" "generation_config.json" "preprocessor_config.json" "tokenizer.json" \
    "tokenizer_config.json" "vocab.json" "merges.txt" "chat_template.json" "LICENSE" "README.md" \
    --local-dir "$LINGBOT_ROOT/checkpoints/Qwen2.5-VL-3B-Instruct" || exit 1

step "one RoboTwin 2.0 task in LeRobot v3.0 format: click_bell, aloha-agilex, clean, 50 episodes"
"$HF" download hxma/RoboTwin-LeRobot-v3.0 --repo-type dataset \
    --include "click_bell/aloha-agilex_clean_50/*" "README.md" \
    --local-dir "$LINGBOT_ROOT/data/robotwin_lerobot_v30" || exit 1

step "check the imports"
PYTHONPATH=$REPO/third_party/lingbot-vla "$PY" -c "
import torch, transformers, flash_attn, lerobot, av
from lingbotvla.models.vla.pi0.modeling_lingbot_vla import LingbotVlaPolicy
print('torch', torch.__version__, 'transformers', transformers.__version__, 'flash_attn', flash_attn.__version__)
print('av', av.__version__, 'codecs with av1:', sorted(c for c in av.codecs_available if 'av1' in c))
" || exit 1
step "done"
