#!/bin/bash
# Create the Python environment of the RP1 integration (ours) and clone what it reads.
# Run one time on a node with internet (login node or max-wng*). About 1.7 GB, 3 minutes.
#
#   bash integrations/rp1/install_env.sh
#
# Variables:
#   RP1_ROOT   target root. Default /data/dust/group/it/crystalsfirst/aytac/rp1
#
# Result:
#   $RP1_ROOT/venv                        Python 3.12: mujoco 4.0.1, onnxruntime 1.32.0, rerun-sdk 0.44.0
#   $RP1_ROOT/clones/roboparty_inference  deploy configs and ONNX policies (GPL-3.0), read at run time
#   third_party/rp1_description           model files (no license file), if the directory is absent
#
# The script changes no pixi file and no existing environment of the repository.

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
RP1_ROOT=${RP1_ROOT:-/data/dust/group/it/crystalsfirst/aytac/rp1}
INFERENCE_SHA=fd7dfc9d879f8c9864ee895656b2ebad3784c7ee
DESCRIPTION_SHA=7b7d807e52cbec23f22f36444ed3129f082d76ca

source /etc/profile.d/modules.sh
module load maxwell pixi
export UV_CACHE_DIR=$RP1_ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$RP1_ROOT/uv_python
mkdir -p "$RP1_ROOT/clones"

fetch_commit() {   # directory, url, commit
    if [[ ! -d $1/.git ]]; then
        git init -q "$1"
        git -C "$1" remote add origin "$2"
        git -C "$1" fetch -q --depth 1 origin "$3"
        git -C "$1" checkout -q FETCH_HEAD
    fi
    echo "[rp1_env] $(basename "$1") at $(git -C "$1" rev-parse --short HEAD)"
}
fetch_commit "$RP1_ROOT/clones/roboparty_inference" https://github.com/Roboparty/roboparty_inference.git "$INFERENCE_SHA"
if [[ ! -d $REPO/third_party/rp1_description/mjcf ]]; then
    git clone -q https://github.com/Roboparty/RP1_description.git "$REPO/third_party/rp1_description"
    git -C "$REPO/third_party/rp1_description" checkout -q "$DESCRIPTION_SHA"
fi
echo "[rp1_env] rp1_description at $(git -C "$REPO/third_party/rp1_description" rev-parse --short HEAD)"

cd "$RP1_ROOT"
if [[ ! -x venv/bin/python ]]; then
    pixi exec uv venv venv --python 3.12 --managed-python
fi
pixi exec uv pip install --python venv/bin/python -r "$HERE/requirements.lock.txt"

PYTHONDONTWRITEBYTECODE=1 venv/bin/python - <<'PY'
import importlib.metadata as md
for name in ("mujoco", "onnxruntime", "rerun-sdk", "numpy", "pyyaml", "pytest"):
    print(f"[rp1_env] {name} {md.version(name)}")
PY
echo "[rp1_env] done: $RP1_ROOT/venv"
