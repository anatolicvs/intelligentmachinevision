#!/usr/bin/env bash
# Environment and weights of TokenGS++ (plugin recon.tokengs, experiments/splat_race.py). Run once, with internet:
#
#   CUDA_HOME=/path/to/cuda-12.6 bash real2sim2real/envs/tokengs.sh [FOLDER]
#
# FOLDER: default $R2S_ROOT/envs/tokengs. The pipeline looks only in $IMV_DATA/real2sim2real/envs/tokengs.
# Needs third_party/TokenGS (git submodule update --init third_party/TokenGS) and a CUDA 12 toolkit for one small extension.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
OUT=${1:-${R2S_ROOT:-$IMV_DATA/real2sim2real}/envs/tokengs}; : "${CUDA_HOME:?set CUDA_HOME to a CUDA 12 toolkit}"
export PATH=$CUDA_HOME/bin:$PATH TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" UV_CACHE_DIR=$OUT/uv_cache
mkdir -p "$OUT"
[[ -x $OUT/venv/bin/python ]] || pixi exec uv venv -p 3.11 "$OUT/venv"
pip() { pixi exec uv pip install -p "$OUT/venv/bin/python" "$@"; }
pip setuptools wheel ninja "numpy<2" torch==2.7.0 torchvision --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
pip tyro einops accelerate==0.28.0 "imageio[ffmpeg]" lpips packaging Pillow safetensors scikit-image tqdm plyfile tensorboard matplotlib huggingface_hub gsplat==1.5.3
pip --no-build-isolation "fused-ssim @ git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38"
"$OUT/venv/bin/python" -c "import gsplat.cuda._backend"     # gsplat compiles its GPU part at the first import; do it once, here
"$OUT/venv/bin/python" - "$OUT/weights" <<'PY'
import hashlib, sys
from huggingface_hub import hf_hub_download
file = hf_hub_download("jiaweir/tokengs", "checkpoints_tokengspp/tokengspp_8v_512_l2lpips.safetensors", local_dir=sys.argv[1])
found = hashlib.sha256(open(file, "rb").read()).hexdigest()
if found != "ccbf7b1d18f53ae71184413af4ddc31762dfb8254720d955559b1178c20dd3d8":
    raise SystemExit(f"the weights differ from the tested ones: {found}")
print("weights:", file)
PY
