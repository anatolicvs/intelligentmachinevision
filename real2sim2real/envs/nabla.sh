#!/usr/bin/env bash
# Build the environment of the NablaEngine benchmark. Run once, with internet:
#
#   git submodule update --init third_party/NablaEngine
#   bash real2sim2real/envs/nabla.sh
#
# Result: $R2S_ROOT/envs/nabla (default $IMV_DATA/real2sim2real/envs/nabla), CPython 3.12.
# The exact versions after the install go to real2sim2real/envs/nabla.pins.txt.
# At run time NablaEngine compiles each scene once with nvcc of a CUDA 12 toolkit: set NVCC=/path/to/cuda-12.x/bin/nvcc.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
mkdir -p "$ROOT/envs"
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_LINK_MODE=copy
PY=$ROOT/envs/nabla/bin/python
if [[ ! -x $PY ]]; then
  pixi exec uv venv --python 3.12 "$ROOT/envs/nabla"
fi
pixi exec uv pip install --python "$PY" --index-strategy unsafe-best-match -r "$REPO/real2sim2real/envs/nabla.in" \
  -c <(bash "$REPO/real2sim2real/envs/pins.sh" nabla)
pixi exec uv pip install --python "$PY" --no-deps "$REPO/third_party/NablaEngine"
pixi exec uv pip freeze --python "$PY" | sed "s|file://$REPO/|./|" > "$REPO/real2sim2real/envs/nabla.pins.txt"
env -u PYTHONPATH "$PY" -c "import torch, mujoco, nablaengine; print('[nabla.sh] nablaengine', nablaengine.__version__, 'mujoco', mujoco.__version__, 'torch', torch.__version__)"
