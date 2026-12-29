#!/usr/bin/env bash
# Build the reconstruction environment of the testbed (plugin recon.gsplat). Run once, with internet:
#
#   bash real2sim2real/envs/gsplat.sh
#
# Result: $R2S_ROOT/envs/gsplat (default $IMV_DATA/real2sim2real/envs/gsplat), CPython 3.10.
# The exact versions after the install go to real2sim2real/envs/gsplat.pins.txt.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
mkdir -p "$ROOT/envs"
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_LINK_MODE=copy
PY=$ROOT/envs/gsplat/bin/python
if [[ ! -x $PY ]]; then
  pixi exec uv venv --python 3.10 "$ROOT/envs/gsplat"
fi
pixi exec uv pip install --python "$PY" --index-strategy unsafe-best-match -r "$REPO/real2sim2real/envs/gsplat.in" \
  -c <(bash "$REPO/real2sim2real/envs/pins.sh" gsplat)
# Depth Anything 3 (Apache-2.0 code; DA3METRIC-LARGE weights Apache-2.0) at a pinned commit, without its demo
# dependencies (open3d, gradio, xformers), as in perception/rememsplat/env/pyproject.toml.
pixi exec uv pip install --python "$PY" --no-deps \
  "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
pixi exec uv pip freeze --python "$PY" | sed "s|file://$REPO/|./|" > "$REPO/real2sim2real/envs/gsplat.pins.txt"
env -u PYTHONPATH "$PY" -c "import gsplat, torch; print('[gsplat.sh] gsplat', gsplat.__version__, 'torch', torch.__version__)"
