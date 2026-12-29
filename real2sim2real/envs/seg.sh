#!/usr/bin/env bash
# Build the segmentation environment of the testbed (plugin segment.florence_sam2). Run once, with internet:
#
#   bash real2sim2real/envs/seg.sh
#
# Result: $R2S_ROOT/envs/seg (default $IMV_DATA/real2sim2real/envs/seg), CPython 3.12.
# The exact versions after the install go to real2sim2real/envs/seg.pins.txt.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
mkdir -p "$ROOT/envs"
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export UV_LINK_MODE=copy
PY=$ROOT/envs/seg/bin/python
if [[ ! -x $PY ]]; then
  pixi exec uv venv --python 3.12 "$ROOT/envs/seg"
fi
pixi exec uv pip install --python "$PY" --index-strategy unsafe-best-match -r "$REPO/real2sim2real/envs/seg.in" \
  -c <(bash "$REPO/real2sim2real/envs/pins.sh" seg)
pixi exec uv pip freeze --python "$PY" | sed "s|file://$REPO/|./|" > "$REPO/real2sim2real/envs/seg.pins.txt"
env -u PYTHONPATH "$PY" -c "import torch, transformers; from transformers import Florence2ForConditionalGeneration, Sam2Model; print('[seg.sh] transformers', transformers.__version__, 'torch', torch.__version__)"
