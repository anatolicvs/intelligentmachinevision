#!/usr/bin/env bash
# Build the G1 locomotion training environment of the testbed (real2sim2real/robots/g1_loco). Run once, with internet:
#
#   bash real2sim2real/envs/g1loco.sh
#
# Result: $R2S_ROOT/envs/g1loco (default $IMV_DATA/real2sim2real/envs/g1loco), CPython 3.12,
# JAX with CUDA 12, Brax PPO, MuJoCo MJX 4.0.1 and the MuJoCo Playground snapshot of the rss2025 folder
# (Apache-2.0) from the pinned submodule third_party/mujoco_playground, installed without its dependencies.
# The exact versions after the install go to real2sim2real/envs/g1loco.pins.txt.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
mkdir -p "$ROOT/envs"
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_LINK_MODE=copy
PY=$ROOT/envs/g1loco/bin/python
if [[ ! -x $PY ]]; then
  pixi exec uv venv --python 3.12 "$ROOT/envs/g1loco"
fi
pixi exec uv pip install --python "$PY" -r "$REPO/real2sim2real/envs/g1loco.in" \
  -c <(bash "$REPO/real2sim2real/envs/pins.sh" g1loco)
# Playground 0.2.0 (rss2025 folder): the G1 joystick task, the Brax wrapper and the gait helper.
pixi exec uv pip install --python "$PY" --no-deps "$REPO/third_party/mujoco_playground/rss2025"
pixi exec uv pip freeze --python "$PY" | sed "s|file://$REPO/|./|" > "$REPO/real2sim2real/envs/g1loco.pins.txt"
env -u PYTHONPATH "$PY" -c "import jax, brax, mujoco, mujoco_playground; \
print('[g1loco.sh] jax', jax.__version__, 'brax', brax.__version__, 'mujoco', mujoco.__version__)"
