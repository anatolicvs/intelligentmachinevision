#!/usr/bin/env bash
# Environment of the RoboSplat upstream check (check.py), in $ROBOSPLAT_ROOT (default $IMV_DATA/robosplat):
#   src/      a copy of third_party/RoboSplat (git archive at the recorded commit) plus its data folder
#             (public Google Drive folder of the RoboSplat README, fetched with gdown, no account)
#   venv/     uv project upstream/env (Python 3.10, torch 2.4.1 cu124, gsplat 1.5.3, SAPIEN, mplib, ...)
#   build/    PyTorch3D v0.7.7 and the Inria diff-gaussian-rasterization of RoboSplat, compiled with the
#             pixi tool environment upstream/toolenv (CUDA 12.4 compiler and headers from conda-forge)
# The Inria rasterizer is non-commercial (third_party/RoboSplat/third_party/diff-gaussian-rasterization/LICENSE.md)
# and the RoboSplat data states no license: both stay in $ROBOSPLAT_ROOT. Only numbers go to the repository.
# Run from anywhere, on a machine with internet: bash imitation_learning/robosplat/upstream/install.sh
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
R=${ROBOSPLAT_ROOT:-$IMV_DATA/robosplat}
T=$R/toolenv
DRIVE_DATA=https://drive.google.com/drive/folders/1EAnD3wsMzOAqtzS2TRGgrm-B90QgPk14
mkdir -p "$R/build" "$R/data_dl" "$T"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$R/uv_cache} PYTHONNOUSERSITE=1
unset PYTHONPATH

# 1. Source copy (with its third_party rasterizer) and data. The Drive folder holds data.zip, the
#    preprocessing code (gaussian_process/) and a video.
if [[ ! -f $R/src/UPSTREAM_COMMIT ]]; then
  mkdir -p "$R/src"
  git -C "$REPO/third_party/RoboSplat" archive HEAD | tar -x -C "$R/src"
  git -C "$REPO/third_party/RoboSplat" rev-parse HEAD > "$R/src/UPSTREAM_COMMIT"
fi
if [[ ! -d $R/src/data/gaussian ]]; then
  pixi exec --spec gdown gdown --folder "$DRIVE_DATA" -O "$R/data_dl"
  (cd "$R/src" && unzip -q -o "$R/data_dl/data.zip")
fi

# 2. Python environment.
UV_PROJECT_ENVIRONMENT=$R/venv pixi exec uv sync --frozen --inexact --project "$HERE/env"

# 3. CUDA extensions, built with the tool environment. A second run skips them.
if ! "$R/venv/bin/python" -c "import diff_gaussian_rasterization, pytorch3d.ops" 2>/dev/null; then
  cp "$HERE/toolenv/pixi.toml" "$HERE/toolenv/pixi.lock" "$T/"
  (cd "$T" && pixi install --frozen)
  [[ -d $R/build/pytorch3d ]] || git clone -q https://github.com/facebookresearch/pytorch3d.git "$R/build/pytorch3d"
  git -C "$R/build/pytorch3d" checkout -q v0.7.7
  cd "$T"
  pixi run --frozen bash -c "
    export CUDA_HOME=\$CONDA_PREFIX FORCE_CUDA=1 MAX_JOBS=16 TORCH_CUDA_ARCH_LIST='7.0;8.0;8.9;9.0'
    export CUB_HOME=\$CONDA_PREFIX/targets/x86_64-linux/include
    uv pip install --python '$R/venv/bin/python' --no-build-isolation '$R/src/third_party/diff-gaussian-rasterization'
    uv pip install --python '$R/venv/bin/python' --no-build-isolation '$R/build/pytorch3d'"
fi
"$R/venv/bin/python" -c "import diff_gaussian_rasterization, gsplat, pytorch3d.ops; print('RoboSplat environment ready')"
