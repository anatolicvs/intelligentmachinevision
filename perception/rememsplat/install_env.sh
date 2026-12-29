#!/usr/bin/env bash
# Build the environment of this lesson (perception/rememsplat/README.md). Run it once, from the repository root, on a
# machine with internet:
#
#   bash perception/rememsplat/install_env.sh
#
# Result, under $REMEMSPLAT_ROOT (default $IMV_DATA/rememsplat), about 14 GB:
#   src/         a git archive of third_party/ReMemSplat at the pinned commit (Apache-2.0)
#   resplat/     a git archive of cvg/resplat at the pinned commit (MIT): the update module of the refiner
#   venv/        uv environment from env/uv.lock: CPython 3.10, torch 2.6.0+cu124, gsplat 1.5.3, pointops
#   weights/     rememsplat_generator.tar (6.47 GB) and rememsplat_refiner.pt, checked by SHA-256. License CC BY-NC 4.0:
#                non-commercial use only. They contain the Depth Anything 3 Giant weights.
#   torch_home/  torchvision VGG-16 weights for LPIPS
#   uv_python/   the CPython of the environment
#
# The build folder holds the compiler (pixi: CUDA 12.4 nvcc, GCC 12) and the uv cache. BUILD_DIR names it, for example
# on a local disk. The script removes it at the end. KEEP_BUILD=1 keeps it.
# The metric depth model of the upstream protocol (DA3NESTED-GIANT-LARGE, 6.76 GB, CC BY-NC 4.0) is not part of the
# install: slurms/rememsplat.sh fetches it to the local disk of the node for the stages that need it.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${REMEMSPLAT_ROOT:-$IMV_DATA/rememsplat}
LESSON=$REPO/perception/rememsplat
BUILD=${BUILD_DIR:-$ROOT/build}
COMMIT=329e0a91199395a889de1aa59a562baf6b5a6d0b          # cvlab-kaist/ReMemSplat
RESPLAT_COMMIT=cae7ddc4cdbd80e05e9f5fa00f5ea02c4e9056b1  # cvg/resplat
mkdir -p "$ROOT" "$BUILD/toolenv"
export UV_CACHE_DIR=$BUILD/uv_cache UV_PYTHON_INSTALL_DIR=$ROOT/uv_python UV_LINK_MODE=copy
export PYTHONNOUSERSITE=1 TORCH_HOME=$ROOT/torch_home
unset PYTHONPATH

# 1. Upstream code: copies of the pinned commits, so that the submodule stays clean.
if [[ $(cat "$ROOT/src/UPSTREAM_COMMIT" 2>/dev/null) != "$COMMIT" ]]; then
  [[ -e $REPO/third_party/ReMemSplat/pyproject.toml ]] || git -C "$REPO" submodule update --init third_party/ReMemSplat
  mkdir -p "$ROOT/src"
  git -C "$REPO/third_party/ReMemSplat" archive "$COMMIT" | tar -x -C "$ROOT/src"
  echo "$COMMIT" > "$ROOT/src/UPSTREAM_COMMIT"
fi
if [[ $(cat "$ROOT/resplat/UPSTREAM_COMMIT" 2>/dev/null) != "$RESPLAT_COMMIT" ]]; then
  git init -q "$BUILD/resplat"
  git -C "$BUILD/resplat" fetch -q --depth 1 https://github.com/cvg/resplat.git "$RESPLAT_COMMIT"
  mkdir -p "$ROOT/resplat"
  git -C "$BUILD/resplat" archive "$RESPLAT_COMMIT" | tar -x -C "$ROOT/resplat"
  echo "$RESPLAT_COMMIT" > "$ROOT/resplat/UPSTREAM_COMMIT"
fi

# 2. Compiler environment.
cp "$REPO/imitation_learning/robosplat/upstream/toolenv/"pixi.{toml,lock} "$BUILD/toolenv/"
(cd "$BUILD/toolenv" && pixi install --frozen)

# 3. Python environment. gsplat and pointops compile here, once, so that no job needs a compiler.
(cd "$BUILD/toolenv" && UV_PROJECT_ENVIRONMENT=$ROOT/venv pixi run --frozen bash -c "
  export CUDA_HOME=\$CONDA_PREFIX MAX_JOBS=\${MAX_JOBS:-8} TORCH_CUDA_ARCH_LIST='7.0;7.5;8.0;8.9;9.0'
  uv sync --frozen --project '$LESSON/env'")

# 4. Weights, pinned by revision and checked by SHA-256; then the network of the LPIPS metric.
"$ROOT/venv/bin/python" -m perception.rememsplat.fetch weights --out "$ROOT/weights"
"$ROOT/venv/bin/python" -c "import lpips; lpips.LPIPS(net='vgg', verbose=False)"

"$ROOT/venv/bin/python" -c "import torch, gsplat.csrc, pointops, depth_anything_3.api; print('[install_env] torch', torch.__version__)"
(cd "$BUILD/toolenv" && pixi run --frozen uv pip freeze --python "$ROOT/venv/bin/python") > "$LESSON/env/pins.txt"
[[ ${KEEP_BUILD:-0} == 1 ]] || rm -rf "$BUILD"
echo "[install_env] done: $ROOT/venv/bin/python"
