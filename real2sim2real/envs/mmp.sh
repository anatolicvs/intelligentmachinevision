#!/usr/bin/env bash
# Build the environment of the parallel grasp preview (plugin demos.openarm_preview, real2sim2real/README.md).
# Metamorphysics is the physics engine of arXiv 2612.29337. The wheel holds a CPU engine, which the plugin uses.
# Its CUDA rigid-body kernels are built for one GPU architecture (SM 120), so an A100, L40S or H200 cannot run them.
# Run it once, from the repository root, on a machine with internet:
#
#   bash real2sim2real/envs/mmp.sh
#
# Result: envs/mmp/ under $R2S_ROOT (default $IMV_DATA/real2sim2real), a uv environment with CPython 3.12.
# The exact versions after the install go to real2sim2real/envs/mmp.pins.txt.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
mkdir -p "$ROOT/envs"
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_LINK_MODE=copy
PY=$ROOT/envs/mmp/bin/python
if [[ ! -x $PY ]]; then
  pixi exec uv venv --python 3.12 "$ROOT/envs/mmp"
fi
pixi exec uv pip install --python "$PY" -r "$REPO/real2sim2real/envs/mmp.in" \
  -c <(bash "$REPO/real2sim2real/envs/pins.sh" mmp)
pixi exec uv pip freeze --python "$PY" | sed "s|file://$REPO/|./|" > "$REPO/real2sim2real/envs/mmp.pins.txt"
echo "[mmp.sh] done: $PY"
