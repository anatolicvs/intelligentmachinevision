#!/usr/bin/env bash
# Build the ReCoSplat environment of this lesson (perception/recosplat/README.md). Run it once, from the repository
# root, on a machine with internet:
#
#   bash perception/recosplat/install_env.sh
#
# Result, under $RECOSPLAT_ROOT (default $IMV_DATA/recosplat):
#   src/          a git archive of third_party/ReCoSplat at the pinned commit; the model code runs from here
#   venv/         uv environment from the upstream lock file: CPython 3.10.18, torch 2.5.1+cu121, gsplat 1.5.3
#   weights/      recosplat.safetensors (4.49 GB, MIT model card), checked by SHA-256
#   torch_home/   torchvision VGG-16 weights for LPIPS
#   uv_python/    the CPython 3.10.18 of the environment
# The build folder holds the compiler (pixi: CUDA 12.4 nvcc, GCC 12, the files of the RoboSplat lesson) and the uv
# cache, together about 17 GB. The script removes it at the end. BUILD_DIR names another place, for example a local
# disk. KEEP_BUILD=1 keeps it.
# The exact versions after the install go to perception/recosplat/env/pins.txt.
#
# Two packages hold CUDA code: gsplat (Apache-2.0) and diff-gaussian-rasterization-w-pose (Inria, non-commercial).
# Both are compiled here, once, so that no job needs a compiler.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${RECOSPLAT_ROOT:-$IMV_DATA/recosplat}
COMMIT=2aed81e3c4a591b487eb2a8630df12124521e229
LESSON=$REPO/perception/recosplat
BUILD=${BUILD_DIR:-$ROOT/build}
mkdir -p "$ROOT" "$BUILD/toolenv"
export UV_CACHE_DIR=$BUILD/uv_cache UV_PYTHON_INSTALL_DIR=$ROOT/uv_python UV_LINK_MODE=copy
export PYTHONNOUSERSITE=1 TORCH_HOME=$ROOT/torch_home
unset PYTHONPATH

# 1. Upstream code: a copy of the pinned commit, so the submodule stays clean.
if [[ ! -f $ROOT/src/UPSTREAM_COMMIT || $(cat "$ROOT/src/UPSTREAM_COMMIT") != "$COMMIT" ]]; then
  [[ -e $REPO/third_party/ReCoSplat/pyproject.toml ]] || git -C "$REPO" submodule update --init third_party/ReCoSplat
  mkdir -p "$ROOT/src"
  git -C "$REPO/third_party/ReCoSplat" archive "$COMMIT" | tar -x -C "$ROOT/src"
  echo "$COMMIT" > "$ROOT/src/UPSTREAM_COMMIT"
fi

# 2. Compiler environment.
cp "$REPO/imitation_learning/robosplat/upstream/toolenv/"pixi.{toml,lock} "$BUILD/toolenv/"
(cd "$BUILD/toolenv" && pixi install --frozen)

# 3. Python environment from the upstream lock file. gsplat comes from its locked source package, because the wheel
#    on PyPI holds no compiled kernel and would compile at the first call on the GPU node. The three packages of the
#    lesson (pytest, Matplotlib, plyfile) get the versions of env/pins.txt, also for their dependencies.
(cd "$BUILD/toolenv" && UV_PROJECT_ENVIRONMENT=$ROOT/venv pixi run --frozen bash -c "
  export CUDA_HOME=\$CONDA_PREFIX MAX_JOBS=\${MAX_JOBS:-8} TORCH_CUDA_ARCH_LIST='7.0;7.5;8.0;8.9;9.0'
  uv sync --frozen --no-binary-package gsplat --no-install-project --project '$ROOT/src'
  grep '==' '$LESSON/env/pins.txt' > '$BUILD/constraints.txt'
  uv pip install --python '$ROOT/venv/bin/python' -c '$BUILD/constraints.txt' pytest==8.4.2 matplotlib==3.10.7 plyfile==1.1.2")

# 4. Weights of the model and of the LPIPS metric.
"$ROOT/venv/bin/python" -m perception.recosplat.fetch weights --out "$ROOT/weights"
"$ROOT/venv/bin/python" -c "import lpips; lpips.LPIPS(net='vgg', verbose=False)"

"$ROOT/venv/bin/python" -c "import gsplat.csrc, diff_gaussian_rasterization, torch; print('[install_env] torch', torch.__version__)"
(cd "$BUILD/toolenv" && pixi run --frozen uv pip freeze --python "$ROOT/venv/bin/python") > "$LESSON/env/pins.txt"
[[ ${KEEP_BUILD:-0} == 1 ]] || rm -rf "$BUILD/toolenv" "$BUILD/uv_cache"
echo "[install_env] done: $ROOT/venv/bin/python"
