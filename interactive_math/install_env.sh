#!/bin/bash
# Build the Python environment of interactive_math/ outside the repository (ours).
# marimo runs the notebooks; wigglystuff gives TangleLatex (draggable numbers in a formula);
# Playwright drives the local headless Chrome for the drag test; uv is needed by `marimo export html-wasm`.
#
#   bash interactive_math/install_env.sh            # build or update the environment
#   IM=${IMV_DATA:-$HOME/imv_data}/interactive_math; $IM/venv/bin/marimo --version
#
# IM: the folder of the environment. Default $IMV_DATA/interactive_math (tools/env.sh sets IMV_DATA).
# Versions: interactive_math/requirements.lock.txt (checked on 2026-11-29).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
source "$REPO/tools/env.sh"
IM=${IM:-$IMV_DATA/interactive_math}
export UV_CACHE_DIR=$IM/uv_cache UV_PYTHON_INSTALL_DIR=$IM/uv_python
mkdir -p "$IM"
[[ -x $IM/venv/bin/python ]] || pixi exec uv venv "$IM/venv" --python 3.12
pixi exec uv pip install --python "$IM/venv/bin/python" -r "$HERE/requirements.lock.txt"
"$IM/venv/bin/python" -c "import marimo, wigglystuff; print('marimo', marimo.__version__, 'wigglystuff', wigglystuff.__version__)"
