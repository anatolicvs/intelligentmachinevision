#!/usr/bin/env bash
# Build the Python environment `demo`: cameras, masks, 3D Gaussians and robots on one GPU. Run once, with internet:
#
#   CUDA_HOME=/path/to/cuda-12 bash real2sim2real/envs/demo.sh
#
# gsplat has no ready wheel for this PyTorch, so the script compiles it once (a CUDA 12 toolkit and g++, about 20 minutes).
# Result: $R2S_ROOT/envs/demo (default $IMV_DATA/real2sim2real/envs/demo), CPython 3.13.
# The exact versions after the install go to real2sim2real/envs/demo.pins.txt.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
mkdir -p "$ROOT/envs"
export UV_CACHE_DIR=$ROOT/uv_cache UV_PYTHON_INSTALL_DIR=$ROOT/uv_python UV_LINK_MODE=copy
export UV_PYTHON_PREFERENCE=only-managed    # the Python of the system often comes without the headers that gsplat needs
ENV=$ROOT/envs/demo PY=$ROOT/envs/demo/bin/python
[[ -x $PY ]] || pixi exec uv venv --python 3.13 "$ENV"
pixi exec uv pip install --python "$PY" --index-strategy unsafe-best-match -r "$REPO/real2sim2real/envs/demo.in" \
  -c <(bash "$REPO/real2sim2real/envs/pins.sh" demo)
pixi exec uv pip install --python "$PY" --no-deps "git+https://github.com/facebookresearch/vggt@a288dd0"   # its own list pins an old PyTorch
if ! env -u PYTHONPATH "$PY" -c "import torch, gsplat.csrc" 2>/dev/null; then
  : "${CUDA_HOME:?set CUDA_HOME to a CUDA 12 toolkit}"
  SRC=$(mktemp -d)
  git clone -q --depth 1 -b v1.5.3 --recurse-submodules https://github.com/nerfstudio-project/gsplat "$SRC/gsplat"
  (cd "$SRC/gsplat" && PATH=$ENV/bin:$CUDA_HOME/bin:$PATH TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0" "$PY" setup.py -q bdist_wheel)
  pixi exec uv pip install --python "$PY" --no-deps --reinstall "$SRC"/gsplat/dist/gsplat-*.whl
  rm -rf "$SRC"
fi
pixi exec uv pip freeze --python "$PY" | sed "s|^gsplat @ file:.*|gsplat==1.5.3|" > "$REPO/real2sim2real/envs/demo.pins.txt"
# The kernel needs the programs of this environment on its PATH, the CUDA toolkit (the notebook compiles 3DGRUT with it)
# and the folder for the networks (22 GB).
"$PY" -m ipykernel install --user --name r2s_demo --display-name "real2sim2real demo" ${CUDA_HOME:+--env CUDA_HOME "$CUDA_HOME"} \
  --env PATH "$ENV/bin:/usr/local/bin:/usr/bin:/bin" --env PYTHONNOUSERSITE 1 --env HF_HOME "${HF_HOME:-$IMV_DATA/hf_home}"
env -u PYTHONPATH "$PY" -c "import mujoco, torch, gsplat.csrc; print('[demo.sh] mujoco', mujoco.__version__, 'torch', torch.__version__)"
