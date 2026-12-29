#!/usr/bin/env bash
# Build the viewer environment of the testbed (real2sim2real/tools/view_splat.py). Run once, with internet:
#
#   bash real2sim2real/envs/viewer.sh
#
# Result: $R2S_ROOT/envs/viewer (default $IMV_DATA/real2sim2real/envs/viewer), CPython 3.10.
# The exact versions after the install go to real2sim2real/envs/viewer.pins.txt.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
mkdir -p "$ROOT/envs"
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_LINK_MODE=copy
PY=$ROOT/envs/viewer/bin/python
if [[ ! -x $PY ]]; then
  pixi exec uv venv --python 3.10 "$ROOT/envs/viewer"
fi
pixi exec uv pip install --python "$PY" --index-strategy unsafe-best-match -r "$REPO/real2sim2real/envs/viewer.in" \
  -c <(bash "$REPO/real2sim2real/envs/pins.sh" viewer)
pixi exec uv pip freeze --python "$PY" > "$REPO/real2sim2real/envs/viewer.pins.txt"
env -u PYTHONPATH "$PY" -c "import gsplat, torch, viser; print('[viewer.sh] gsplat', gsplat.__version__, 'torch', torch.__version__, 'viser', viser.__version__)"
