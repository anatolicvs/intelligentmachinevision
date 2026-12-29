#!/usr/bin/env bash
# Build the two environments of the live VLA test (ours), each from its pins file:
#
#   bash integrations/rerun_web/live/install_env.sh            # both
#   bash integrations/rerun_web/live/install_env.sh vllm       # only the vLLM embedding server
#   bash integrations/rerun_web/live/install_env.sh backend    # only the backend (FastAPI, rerun-sdk 0.37.1)
#
# Targets: $IMV_DATA/rerun_web/vllm_venv (13 GB) and $IMV_DATA/rerun_web/live_venv (IMV_DATA defaults to
# ~/imv_data). Needs pixi on PATH (pixi exec uv) and internet. The other two environments of the test come from
# vla/nemotron_vla/install_env.sh (lesson and Playground) and integrations/rerun_web/install_env.sh (browser check).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${IMV_DATA:-$HOME/imv_data}/rerun_web
mkdir -p "$root"
export UV_CACHE_DIR=$root/uv_cache UV_PYTHON_INSTALL_DIR=$root/uv_python
what=${1:-all}

build() {  # build NAME PINS CHECK
  local venv=$root/$1 pins=$2 check=$3
  env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv venv --python 3.12.16 "$venv"
  env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv pip install --python "$venv/bin/python" -r "$pins"
  env -u PYTHONPATH PYTHONNOUSERSITE=1 "$venv/bin/python" -I -c "$check"
}

if [[ $what == all || $what == vllm ]]; then
  build vllm_venv "$here/pins_vllm.txt" \
    "import vllm, torch; assert vllm.__version__ == '0.35.0', vllm.__version__; print('vllm', vllm.__version__, 'torch', torch.__version__)"
fi
if [[ $what == all || $what == backend ]]; then
  build live_venv "$here/pins_backend.txt" \
    "import rerun, fastapi; assert rerun.__version__ == '0.37.1', rerun.__version__; print('rerun-sdk', rerun.__version__, 'fastapi', fastapi.__version__)"
fi
