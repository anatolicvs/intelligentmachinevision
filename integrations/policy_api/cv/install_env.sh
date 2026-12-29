#!/usr/bin/env bash
# Add the packages of integrations/policy_api/cv (ours) to the policy API venv, as a separate folder.
#
#   bash integrations/policy_api/install_env.sh       # first: the policy API venv (numpy, OpenCV, torch, ...)
#   bash integrations/policy_api/cv/install_env.sh    # then: kornia into $POLICY_API_ROOT/cv_overlay
#   bash integrations/policy_api/cv/install_env.sh --weights   # also download the learned matcher weights
#
# The overlay holds only the hash-pinned wheels of env/requirements.lock.txt. cv/run.sh puts it on PYTHONPATH,
# so no package of the venv changes. --weights fills $POLICY_API_ROOT/cv/torch_home (DISK, LightGlue, LoFTR),
# so that a compute node without internet can run the learned matchers.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
root=${POLICY_API_ROOT:-$IMV_DATA/policy_api}
venv=$root/venv
overlay=$root/cv_overlay
[[ -x $venv/bin/python ]] || { echo "missing $venv: run integrations/policy_api/install_env.sh first" >&2; exit 1; }
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv pip install --quiet --target "$overlay" --no-deps \
    --require-hashes --python-version 3.12 --python-platform x86_64-manylinux_2_34 -r "$here/env/requirements.lock.txt"
env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH="$overlay" "$venv/bin/python" -c '
import cv2, kornia, numpy, torch
print("[cv install] kornia", kornia.__version__, "opencv", cv2.__version__, "numpy", numpy.__version__,
      "torch", torch.__version__)'
if [[ ${1:-} == --weights ]]; then
  mkdir -p "$root/cv/torch_home"
  env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH="$repo:$overlay" TORCH_HOME="$root/cv/torch_home" CV_DEVICE=cpu \
      "$venv/bin/python" -m integrations.policy_api.cv.learned --download
fi
