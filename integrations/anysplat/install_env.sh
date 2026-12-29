#!/usr/bin/env bash
# Build the AnySplat environment of this lesson (integrations/anysplat/README.md, section 3).
# Run it once, from the repository root, on a machine with internet:
#
#   bash integrations/anysplat/install_env.sh
#
# Result, under $ANYSPLAT_ROOT (default $IMV_DATA/anysplat):
#   venv/        uv virtual environment, CPython 3.10, torch 2.2.0+cu121 (the upstream versions)
#   hf_home/     Hugging Face cache: lhjiang/anysplat (MIT model card) only
#   torch_home/  torchvision VGG-16 weights for LPIPS
#   uv_cache/, uv_python/
# The exact versions after the install go to integrations/anysplat/env/pins.txt.
# Upstream source: third_party/AnySplat at commit 5f5e208 (plain clone, read at run time, never copied).
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${ANYSPLAT_ROOT:-$IMV_DATA/anysplat}
mkdir -p "$ROOT"
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_LINK_MODE=copy
PY=$ROOT/venv/bin/python
if [[ ! -x $PY ]]; then
  pixi exec uv venv --python 3.10 "$ROOT/venv"
fi
pip_install() { pixi exec uv pip install --python "$PY" "$@"; }
# 1. PyTorch 2.2.0 with CUDA 12.1, as in the upstream README (section Installation).
pip_install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
# 2. The compiled extensions of upstream requirements.txt, built for torch 2.2 and CUDA 12.1.
pip_install xformers==0.0.24 numpy==1.25.0
pip_install torch_scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
pip_install "https://github.com/nerfstudio-project/gsplat/releases/download/v1.4.0/gsplat-1.4.0%2Bpt22cu121-cp310-cp310-linux_x86_64.whl"
# 3. The pure-Python packages that the inference and evaluation code imports.
#    Left out on purpose: pytorch3d (no import in src/), gradio and open3d (demo only), black and ruff.
pip_install -r "$REPO/integrations/anysplat/env/requirements.in" numpy==1.25.0 torch==2.2.0 torchvision==0.17.0
"$PY" -m pip --version >/dev/null 2>&1 || true
pixi exec uv pip freeze --python "$PY" > "$REPO/integrations/anysplat/env/pins.txt"
echo "[install_env] done: $PY"
