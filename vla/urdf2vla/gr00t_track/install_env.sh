#!/usr/bin/env bash
# Install the GR00T N1.7 side of the urdf2vla lesson without Docker: Isaac-GR00T at the commit that upstream pins,
# its locked Python environment, FFmpeg 7 for torchcodec, the model weights and upstream's Franka dataset.
#
# Upstream builds the Docker image urdf2vla/gr00t:23ace64 (docker/build.sh gr00t): the Isaac-GR00T Dockerfile
# ("uv sync --frozen --extra dev" on Python 3.10, then "pip install -e .") plus h5py, pydantic and pyyaml.
# This script runs the same uv steps in a folder of $IMV_DATA.
#
# Usage, from the repository root, on a machine with internet:
#   bash vla/urdf2vla/gr00t_track/install_env.sh            # environment, weights, dataset
#   STEPS=env bash vla/urdf2vla/gr00t_track/install_env.sh  # environment only
# The weights need a Hugging Face token in HF_TOKEN (or in ~/.config/hf/token.env). nvidia/Cosmos-Reason2-2B is gated:
# you must accept its terms on its model page first. Without access the step stops with a clear message.
set -euo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
D=${URDF2VLA_DATA:-$IMV_DATA/urdf2vla}
STEPS=${STEPS:-checkout env ffmpeg weights dataset}
GR00T_COMMIT=23ace64f17aa5015259b8609d371eb61a357c776   # third_party/urdf2vla docker/build.sh (GR00T_COMMIT)
SRC=$D/external/Isaac-GR00T
VENV=$D/gr00t_venv
FF=$D/ffmpeg7
has() { [[ " $STEPS " == *" $1 "* ]]; }
tag="[urdf2vla_gr00t_env]"
export UV_CACHE_DIR=$D/uv_cache UV_PYTHON_INSTALL_DIR=$D/uv_python UV_HTTP_TIMEOUT=300 UV_LINK_MODE=copy
mkdir -p "$D/external" "$D/logs" "$UV_CACHE_DIR"
uv() { pixi exec uv "$@"; }

if has checkout; then
    [[ -d $SRC/.git ]] || GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none https://github.com/NVIDIA/Isaac-GR00T.git "$SRC"
    git -C "$SRC" checkout --quiet --detach "$GR00T_COMMIT"
    echo "$tag Isaac-GR00T $(git -C "$SRC" log --oneline -1)"
fi
if has env; then
    # The Dockerfile: uv sync --frozen --no-install-project --extra dev, then the project itself without dependencies
    (cd "$SRC" && UV_PROJECT_ENVIRONMENT=$VENV uv sync --frozen --no-install-project --extra dev --python 3.10)
    uv pip install --python "$VENV/bin/python" --no-deps -e "$SRC"
    uv pip install --python "$VENV/bin/python" h5py pydantic pyyaml
    uv pip freeze --python "$VENV/bin/python" > "$D/logs/gr00t_venv_freeze.txt"
    echo "$tag venv $(du -sh "$VENV" | cut -f1); freeze in $D/logs/gr00t_venv_freeze.txt"
fi
if has ffmpeg; then
    # torchcodec 0.4.0 loads the shared libraries of FFmpeg 4 to 7 (the image installs them with apt).
    mkdir -p "$FF"
    cat > "$FF/pixi.toml" <<'EOF'
[workspace]
name = "urdf2vla-ffmpeg7"
channels = ["conda-forge"]
platforms = ["linux-64"]

[dependencies]
ffmpeg = "7.*"
EOF
    (cd "$FF" && PIXI_CACHE_DIR=$D/pixi_cache pixi install)
fi
if has weights; then
    if [[ -z ${HF_TOKEN:-} && -f $HOME/.config/hf/token.env ]]; then set -a; . "$HOME/.config/hf/token.env"; set +a; fi
    cd "$REPO" && HF_HOME=$D/hf_home "$VENV/bin/python" -m vla.urdf2vla.gr00t_access --download \
        || { echo "$tag weights: no access (see the message above)" >&2; exit 4; }
fi
if has dataset; then
    # upstream's Franka demonstrations at the revision of pins.DATASETS (public, 2.9 GB)
    read -r repo sha < <(cd "$REPO" && "$VENV/bin/python" -c \
        "from vla.urdf2vla.pins import DATASETS as d; r = next(iter(d)); print(r, d[r])")
    dst=$D/datasets/franka_pickplace_${sha:0:7}
    HF_HOME=$D/hf_home "$VENV/bin/python" -c "from huggingface_hub import snapshot_download as s
s('$repo', repo_type='dataset', revision='$sha', local_dir='$dst')" && echo "$tag dataset $dst"
fi
echo "$tag done"
