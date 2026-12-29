#!/usr/bin/env bash
# Build the environment of the policy optimization (real2sim2real/rl). Run once, with internet:
#
#   git submodule update --init third_party/DexRL
#   bash real2sim2real/envs/dexrl.sh
#
# Result: $R2S_ROOT/envs/dexrl (default $IMV_DATA/real2sim2real/envs/dexrl), CPython 3.12.
# The exact versions after the install go to real2sim2real/envs/dexrl.pins.txt.
# DexRL stays in its submodule and is installed editable: it reads its configs/ folder from the checkout.
# DexRL has the NVIDIA License: research or evaluation only, on NVIDIA hardware. Isaac Sim is not needed.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
mkdir -p "$ROOT/envs"
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_LINK_MODE=copy
PY=$ROOT/envs/dexrl/bin/python
if [[ ! -x $PY ]]; then
  pixi exec uv venv --python 3.12 "$ROOT/envs/dexrl"
fi
pixi exec uv pip install --python "$PY" --index-strategy unsafe-best-match -r "$REPO/real2sim2real/envs/dexrl.in" \
  -c <(bash "$REPO/real2sim2real/envs/pins.sh" dexrl)
pixi exec uv pip install --python "$PY" --no-deps -e "$REPO/third_party/DexRL"
pixi exec uv pip freeze --python "$PY" | sed "s|file://$REPO/|./|" > "$REPO/real2sim2real/envs/dexrl.pins.txt"
env -u PYTHONPATH "$PY" -c "import torch, mujoco, mujoco_warp, warp, dex_rl; print('[dexrl.sh] mujoco', mujoco.__version__, 'warp', warp.__version__, 'torch', torch.__version__)"
