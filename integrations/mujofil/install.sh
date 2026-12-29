#!/usr/bin/env bash
# Install the environment of the mujofil lesson, on a machine with internet. Run from the repository root:
#
#   bash integrations/mujofil/install.sh            # all steps
#   bash integrations/mujofil/install.sh venv       # one step: venv src
#
# The prebuilt wheel mujofil 0.2.6 (PyPI, manylinux_2_34 x86_64) holds the EGL Filament fork, so nothing is
# compiled. uv builds the venv from the frozen env/uv.lock. Everything goes under $MUJOFIL_ROOT
# (default $IMV_DATA/mujofil). The submodule-free clone third_party/mujofil stays clean: the upstream checks
# run in a copy of its pinned commit, without its mujofil/ package folder, so "import mujofil" finds the wheel.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
M=${MUJOFIL_ROOT:-$IMV_DATA/mujofil}
export UV_CACHE_DIR=$M/uv_cache UV_PYTHON_INSTALL_DIR=$M/uv_python UV_LINK_MODE=copy PYTHONNOUSERSITE=1
mkdir -p "$M"

step_venv() {
  UV_PROJECT_ENVIRONMENT=$M/venv pixi exec uv sync --frozen --project integrations/mujofil/env
  env -u PYTHONPATH "$M/venv/bin/python" -c "import mujofil, gsplat, torch; print('venv ok', mujofil.__version__, gsplat.__version__, torch.__version__)"
}

step_src() {
  rm -rf "$M/src"
  mkdir -p "$M/src"
  git -C third_party/mujofil archive --format=tar HEAD | tar -x -C "$M/src"
  rm -rf "$M/src/mujofil" "$M/src/mujofil_warp"
  git -C third_party/mujofil rev-parse HEAD > "$M/src/UPSTREAM_COMMIT"
}

steps=${*:-venv src}
for s in $steps; do
  echo "== install step: $s"
  "step_$s"
done
