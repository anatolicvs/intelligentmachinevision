#!/usr/bin/env bash
# Build the environment of the plugin poses.lingbot. Run once, with internet:
#
#   bash real2sim2real/envs/lingbot.sh
#
# Result: $R2S_ROOT/envs/lingbot (default $IMV_DATA/real2sim2real/envs/lingbot), CPython 3.12.
# The exact versions after the install go to real2sim2real/envs/lingbot.pins.txt.
# The weights (4.6 GB, Apache-2.0, no login) come at the first run into HF_HOME (default $IMV_DATA/hf_home).
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
mkdir -p "$ROOT/envs"
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_LINK_MODE=copy
PY=$ROOT/envs/lingbot/bin/python
if [[ ! -x $PY ]]; then
  pixi exec uv venv --python 3.12 "$ROOT/envs/lingbot"
fi
pixi exec uv pip install --python "$PY" --index-strategy unsafe-best-match -r "$REPO/real2sim2real/envs/lingbot.in" \
  -c <(bash "$REPO/real2sim2real/envs/pins.sh" lingbot)
# LingBot-Map 1.0 (Apache-2.0) at a pinned commit, without its desktop OpenCV.
pixi exec uv pip install --python "$PY" --no-deps \
  "lingbot-map @ git+https://github.com/Robbyant/lingbot-map@238d9d73725a60b38de36b305494a8464f73dbb6"
pixi exec uv pip freeze --python "$PY" | sed "s|file://$REPO/|./|" > "$REPO/real2sim2real/envs/lingbot.pins.txt"
env -u PYTHONPATH "$PY" -c "import torch, pycolmap; from lingbot_map.models.gct_stream import GCTStream; print('[lingbot.sh] torch', torch.__version__, 'pycolmap', pycolmap.__version__)"
