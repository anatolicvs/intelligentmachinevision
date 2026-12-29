#!/usr/bin/env bash
# viser for the Python of the 3DGRUT container (real2sim2real/envs/artifixer.sh), as a folder on PYTHONPATH:
#
#   bash real2sim2real/envs/viser_py312.sh
#
# Result: $R2S_ROOT/envs/viser_py312 (default $IMV_DATA/real2sim2real/envs/viser_py312). The container already has
# numpy, imageio, requests, rich, tqdm, trimesh and typing_extensions; this adds viser and its three missing packages
# without dependencies, so no package of the container is shadowed.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
PY=$ROOT/envs/artifixer/bin/python
[[ -x $PY ]] || { echo "[viser_py312.sh] run real2sim2real/envs/artifixer.sh first" >&2; exit 2; }
"$PY" -m pip install --no-cache-dir --target "$ROOT/envs/viser_py312" --no-deps \
  "viser==1.1.1" "msgspec==0.19.0" "websockets==15.0.1" "zstandard==0.25.0"
PYTHONPATH="$ROOT/envs/viser_py312" "$PY" -c "import viser; print('[viser_py312.sh] viser', viser.__version__)"
