#!/bin/bash
# Create the Python environment for the exploy integration (ours).
# Run one time on a node with internet (login node or max-wng*). About 9 GB, 2 minutes.
#
#   bash integrations/exploy/install_env.sh
#
# Variables:
#   EXPLOY_ROOT   target directory. Default /data/dust/group/it/crystalsfirst/aytac/exploy
#
# The environment is a copy of the package set of third_party/mjlab-agility/.venv
# (requirements.lock.txt) plus onnxruntime. It installs mjlab and exploy as editable packages.
# It does not change third_party/mjlab-agility/.venv or the two submodules.
# --no-sources: the mujoco_warp git package names the index py.mujoco.org for mujoco.
# That index has no mujoco 3.5.0 wheel (see the header of slurms/mjlab_rl.sh).

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
EXPLOY_ROOT=${EXPLOY_ROOT:-/data/dust/group/it/crystalsfirst/aytac/exploy}
VENV=$EXPLOY_ROOT/venv

source /etc/profile.d/modules.sh
module load maxwell pixi
mkdir -p "$EXPLOY_ROOT"
cd "$EXPLOY_ROOT"

if [[ ! -x $VENV/bin/python ]]; then
    pixi exec uv venv "$VENV" --python 3.12 --managed-python
fi
pixi exec uv pip install --python "$VENV/bin/python" \
    -r "$HERE/requirements.lock.txt" \
    --no-sources \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --index-strategy unsafe-best-match
pixi exec uv pip install --python "$VENV/bin/python" --no-deps --no-sources \
    -e "$REPO/third_party/mjlab-agility" \
    -e "$REPO/third_party/exploy"

PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled "$VENV/bin/python" - <<'PY'
import importlib.metadata as md
for name in ("torch", "mjlab", "exploy", "rsl-rl-lib", "mujoco", "mujoco-warp", "onnx", "onnxruntime", "numpy"):
    print(f"[exploy_env] {name} {md.version(name)}")
PY
echo "[exploy_env] done: $VENV"
