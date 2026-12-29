#!/usr/bin/env bash
# Build the Python environment of integrations/policy_api (ours) from the pinned lock file.
#
#   bash integrations/policy_api/install_env.sh            # install from env/requirements.lock.txt
#   bash integrations/policy_api/install_env.sh --lock     # solve env/requirements.in again first
#
# Target: $IMV_DATA/policy_api/venv (about 15 GB; IMV_DATA defaults to ~/imv_data). Needs pixi on PATH
# (the script calls "pixi exec uv") and internet. A machine without a GPU can build it.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
root=${POLICY_API_ROOT:-$IMV_DATA/policy_api}
venv=$root/venv
mkdir -p "$root"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache} UV_PYTHON_INSTALL_DIR=$root/uv_python
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)

if [[ ${1:-} == --lock ]]; then
  "${UV[@]}" pip compile --quiet --python-version 3.12 --python-platform x86_64-manylinux_2_34 \
      --generate-hashes --no-header --no-annotate "$here/env/requirements.in" -o "$here/env/requirements.lock.txt"
  echo "[install] solved env/requirements.lock.txt"
fi
[[ -x $venv/bin/python ]] || "${UV[@]}" venv --quiet --python 3.12.16 "$venv"
"${UV[@]}" pip sync --quiet --python "$venv/bin/python" --require-hashes "$here/env/requirements.lock.txt"
env -u PYTHONPATH PYTHONNOUSERSITE=1 "$venv/bin/python" -I -c '
import vllm, ray, torch, transformers, peft, av
assert vllm.__version__ == "0.35.0", vllm.__version__
assert ray.__version__ == "2.61.0", ray.__version__
print("[install] vllm", vllm.__version__, "ray", ray.__version__, "torch", torch.__version__,
      "transformers", transformers.__version__, "peft", peft.__version__, "av", av.__version__)'
