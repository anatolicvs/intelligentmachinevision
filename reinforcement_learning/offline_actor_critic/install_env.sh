#!/usr/bin/env bash
# Builds the environment of the offline actor-critic lesson outside the repository and downloads the two OGBench
# datasets. Run it one time on a machine with internet, from the repository root:
#
#   bash reinforcement_learning/offline_actor_critic/install_env.sh
#
# What it writes, all under $OAC_ROOT (default $IMV_DATA/offline_actor_critic):
#   venv/          uv environment from reinforcement_learning/offline_actor_critic/uv.lock: CPython 3.12,
#                  torch 2.9.1 (CUDA 12.8 wheels), ogbench 1.2.0, mujoco 3.4.0, numpy 2.2.6, pytest
#   uv_python/     the CPython that uv downloads
#   ogbench_data/  cube-single-play-v0 and antsoccer-arena-navigate-v0 with their validation files (630 MB),
#                  downloaded by ogbench from its own server
#   venv_freeze.txt
set -uo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${OAC_ROOT:-$IMV_DATA/offline_actor_critic}
LESSON=$REPO/reinforcement_learning/offline_actor_critic
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python PYTHONNOUSERSITE=1
unset PYTHONPATH
mkdir -p "$ROOT/logs" "$ROOT/ogbench_data" || exit 1

echo "[install] 1/2 locked environment -> $ROOT/venv"
UV_PROJECT_ENVIRONMENT=$ROOT/venv pixi exec uv sync --frozen --managed-python --python 3.12 --no-install-project \
    --project "$LESSON" >"$ROOT/logs/install_venv.log" 2>&1 || { tail -20 "$ROOT/logs/install_venv.log" >&2; exit 1; }
pixi exec uv pip freeze --python "$ROOT/venv/bin/python" >"$ROOT/venv_freeze.txt"

echo "[install] 2/2 OGBench datasets -> $ROOT/ogbench_data"
OGBENCH_DATA_DIR=$ROOT/ogbench_data "$ROOT/venv/bin/python" -I -c "
import os, ogbench
for name in ['cube-single-play-singletask-task1-v0', 'antsoccer-arena-navigate-singletask-task1-v0']:
    env, train, _ = ogbench.make_env_and_datasets(name, dataset_dir=os.environ['OGBENCH_DATA_DIR'])
    print(name, len(train['observations']), 'transitions')
" || exit 1
echo "[install] done"
