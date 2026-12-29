#!/usr/bin/env bash
# Build the Python environment of integrations/policy_api/edge (ours) from the pinned lock file.
#
#   bash integrations/policy_api/edge/install_env.sh            # install from env/requirements.lock.txt
#   bash integrations/policy_api/edge/install_env.sh --lock     # solve env/requirements.in again first
#
# Target: $POLICY_API_ROOT/edge_venv (default $IMV_DATA/policy_api/edge_venv, about 9 GB). Pins: torch 2.15.0,
# transformers 5.25.1, TensorRT 11.5.0.63 (CUDA 13), nvidia-modelopt 0.48.0, ONNX 1.21.0, ONNX Runtime 1.30.0.
# Needs pixi on PATH (the script calls "pixi exec uv") and internet. A machine without a GPU can build it.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
root=${POLICY_API_ROOT:-$IMV_DATA/policy_api}
venv=$root/edge_venv
mkdir -p "$root"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache} UV_PYTHON_INSTALL_DIR=$root/uv_python
# The TensorRT libs package downloads a 2 GB wheel at install time: give it a temp folder on the data disk.
export TMPDIR=$root/tmp_build
mkdir -p "$TMPDIR"
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)

if [[ ${1:-} == --lock ]]; then
  "${UV[@]}" pip compile --quiet --index-strategy unsafe-best-match --python-version 3.12 \
      --python-platform x86_64-manylinux_2_34 --generate-hashes --no-header --no-annotate \
      "$here/env/requirements.in" -o "$here/env/requirements.lock.txt"
  echo "[edge install] solved env/requirements.lock.txt"
fi
[[ -x $venv/bin/python ]] || "${UV[@]}" venv --quiet --python 3.12.16 "$venv"
"${UV[@]}" pip sync --quiet --index-strategy unsafe-best-match --python "$venv/bin/python" --require-hashes \
    "$here/env/requirements.lock.txt"
env -u PYTHONPATH PYTHONNOUSERSITE=1 "$venv/bin/python" -I -c '
import tensorrt, torch, transformers, onnx, onnxruntime, modelopt
assert tensorrt.__version__ == "11.5.0.63", tensorrt.__version__
assert transformers.__version__ == "5.25.1", transformers.__version__
print("[edge install] tensorrt", tensorrt.__version__, "torch", torch.__version__, "transformers",
      transformers.__version__, "onnx", onnx.__version__, "onnxruntime", onnxruntime.__version__,
      "modelopt", modelopt.__version__)'
