#!/usr/bin/env bash
# Build the Rerun environment of integrations/rerun_web/ (ours): a uv venv with the versions of pins.txt.
#
#   bash integrations/rerun_web/install_env.sh
#
# Target: $IMV_DATA/rerun_web/venv (IMV_DATA defaults to ~/imv_data). Needs pixi on PATH (pixi exec uv).
# The browser check uses a Chrome for Testing binary: set CHROME, or install the iris screenshot tool.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${IMV_DATA:-$HOME/imv_data}/rerun_web
mkdir -p "$root"
export UV_CACHE_DIR=$root/uv_cache UV_PYTHON_INSTALL_DIR=$root/uv_python
env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv venv --python 3.12 "$root/venv"
env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv pip install --python "$root/venv/bin/python" -r "$here/pins.txt"
"$root/venv/bin/python" -c "import rerun; assert rerun.__version__ == '0.37.1', rerun.__version__; print('rerun-sdk', rerun.__version__)"
