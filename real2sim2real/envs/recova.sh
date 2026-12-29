#!/usr/bin/env bash
# Build the environment of the Recova digital twins (third_party/Recova/digital-twin, NVIDIA, Apache-2.0).
# It is separate from the core environment: the reference checksums of Recova need MuJoCo 3.13.0 and NumPy 2.2.6.
# The versions come from the lock file of the submodule. No GPU, no model account.
# Run it once, from the repository root, on a machine with internet:
#
#   git submodule update --init third_party/Recova
#   bash real2sim2real/envs/recova.sh
#
# Result: $R2S_ROOT/envs/recova (default $IMV_DATA/real2sim2real/envs/recova), and envs/recova.pins.txt here.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
export UV_CACHE_DIR=$ROOT/uv_cache UV_PYTHON_INSTALL_DIR=$ROOT/uv_python UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT=$ROOT/envs/recova
# --no-install-project: the package runs from the submodule through PYTHONPATH, so the submodule stays clean.
pixi exec uv sync --locked --python 3.12 --no-install-project --extra test --project "$REPO/third_party/Recova/digital-twin"
pixi exec uv pip freeze --python "$ROOT/envs/recova/bin/python" > "$REPO/real2sim2real/envs/recova.pins.txt"
echo "[recova.sh] done: $ROOT/envs/recova/bin/python"
