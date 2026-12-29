#!/usr/bin/env bash
# Build the core environment of the Real-to-Sim-to-Real testbed (real2sim2real/README.md).
# The core runs the dispatcher, the capture readers, the metric stage, the scene builder,
# the settle check, the robots and the scripted demonstrations. It needs no GPU.
# Run it once, from the repository root, on a machine with internet:
#
#   bash real2sim2real/envs/core.sh
#
# Result, under $R2S_ROOT (default $IMV_DATA/real2sim2real):
#   envs/core/    uv virtual environment, CPython 3.12
#   uv_cache/, uv_python/
# The exact versions after the install go to real2sim2real/envs/core.pins.txt.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
mkdir -p "$ROOT/envs"
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_LINK_MODE=copy
PY=$ROOT/envs/core/bin/python
if [[ ! -x $PY ]]; then
  pixi exec uv venv --python 3.12 "$ROOT/envs/core"
fi
pixi exec uv pip install --python "$PY" -r "$REPO/real2sim2real/envs/core.in" \
  -c <(bash "$REPO/real2sim2real/envs/pins.sh" core)
# SPZ (MIT) from the pinned submodule: the PyPI name "spz" is an unrelated project.
pixi exec uv pip install --python "$PY" "$REPO/third_party/spz"
# The websocket client of openpi (Apache-2.0) for policy rollouts against an openpi policy server. Its numpy<2 pin
# would downgrade numpy under scipy 1.18, so it goes in without dependencies; core.in lists the ones it needs.
pixi exec uv pip install --python "$PY" --no-deps "$REPO/third_party/openpi/packages/openpi-client"
pixi exec uv pip freeze --python "$PY" | sed "s|file://$REPO/|./|" > "$REPO/real2sim2real/envs/core.pins.txt"
echo "[core.sh] done: $PY"
