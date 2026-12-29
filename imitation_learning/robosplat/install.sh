#!/usr/bin/env bash
# Environments of the RoboSplat lesson, in $ROBOSPLAT_ROOT (default $IMV_DATA/robosplat):
#   venv_lesson/   uv project env/ (Python 3.10, torch 2.4.1 cu124, gsplat 1.5.3, lpips): splat, rendering, training
#   torch_home/    the AlexNet weights of LPIPS (torchvision download), so the Slurm job needs no internet
# The MuJoCo side (expert, captures, evaluation) uses the MuJoCo Playground environment of vla/nemotron_vla:
#   bash vla/nemotron_vla/install_env.sh
# Run from anywhere, on a machine with internet: bash imitation_learning/robosplat/install.sh
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
R=${ROBOSPLAT_ROOT:-$IMV_DATA/robosplat}
mkdir -p "$R"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$R/uv_cache} PYTHONNOUSERSITE=1 TORCH_HOME=$R/torch_home
unset PYTHONPATH
UV_PROJECT_ENVIRONMENT=$R/venv_lesson pixi exec uv sync --frozen --project "$HERE/env"
"$R/venv_lesson/bin/python" -c "import lpips; lpips.LPIPS(net='alex', verbose=False)"
PG=${PLAYGROUND_PY:-$IMV_DATA/nemotron_vla/playground_src/.venv/bin/python}
if [[ ! -x $PG ]]; then
  echo "[install] missing $PG: run bash vla/nemotron_vla/install_env.sh" >&2
  exit 1
fi
echo "[install] ready: $R/venv_lesson and $PG"
