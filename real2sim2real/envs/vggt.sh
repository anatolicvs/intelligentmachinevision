#!/usr/bin/env bash
# Build the environment of the plugin poses.vggt and of the lesson integrations/vggt. Run once, with internet:
#
#   git submodule update --init third_party/vggt
#   bash real2sim2real/envs/vggt.sh
#
# Result: $R2S_ROOT/envs/vggt (default $IMV_DATA/real2sim2real/envs/vggt), CPython 3.12.
# The exact versions after the install go to real2sim2real/envs/vggt.pins.txt.
# The weights facebook/VGGT-1B (5.0 GB, CC BY-NC 4.0: no commercial use) come at the first run into HF_HOME.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
mkdir -p "$ROOT/envs"
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_LINK_MODE=copy
PY=$ROOT/envs/vggt/bin/python
if [[ ! -x $PY ]]; then
  pixi exec uv venv --python 3.12 "$ROOT/envs/vggt"
fi
pixi exec uv pip install --python "$PY" --index-strategy unsafe-best-match -r "$REPO/real2sim2real/envs/vggt.in" \
  -c <(bash "$REPO/real2sim2real/envs/pins.sh" vggt)
pixi exec uv pip freeze --python "$PY" | sed "s|file://$REPO/|./|" > "$REPO/real2sim2real/envs/vggt.pins.txt"
PYTHONPATH="$REPO/third_party/vggt" "$PY" -c "import torch, pycolmap; from vggt.models.vggt import VGGT; print('[vggt.sh] torch', torch.__version__, 'pycolmap', pycolmap.__version__)"
