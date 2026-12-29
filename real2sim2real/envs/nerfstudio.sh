#!/usr/bin/env bash
# Build the nerfstudio environment of the splat race (real2sim2real/experiments/splat_race.py). Run once, with internet:
#
#   bash real2sim2real/envs/nerfstudio.sh
#
# Result: $IMV_DATA/nerfstudio/venv, CPython 3.10, torch 2.2.0 with CUDA 12.1 (gsplat 1.4.0 has a ready wheel for it).
# The exact versions after the install go to real2sim2real/envs/nerfstudio.pins.txt.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=$IMV_DATA/nerfstudio
mkdir -p "$ROOT"
export UV_CACHE_DIR=$ROOT/uv_cache UV_PYTHON_INSTALL_DIR=$ROOT/uv_python UV_LINK_MODE=copy
PY=$ROOT/venv/bin/python
[[ -x $PY ]] || pixi exec uv venv --python 3.10 "$ROOT/venv"
pixi exec uv pip install --python "$PY" --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu121 \
  -r "$REPO/real2sim2real/envs/nerfstudio.in"
pixi exec uv pip freeze --python "$PY" > "$REPO/real2sim2real/envs/nerfstudio.pins.txt"
env -u PYTHONPATH "$PY" -c "import gsplat, torch; print('[nerfstudio.sh] gsplat', gsplat.__version__, 'torch', torch.__version__)"
