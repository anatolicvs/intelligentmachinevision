#!/usr/bin/env bash
# CPU environment of Task 9 (residual PPO): Python 3.12, torch for the CPU, MuJoCo, pyarrow and matplotlib.
# Run from the repository root after `source tools/env.sh`, with pixi on the PATH.
# The environment also runs every test of the lesson.
set -euo pipefail
: "${IMV_DATA:?source tools/env.sh first}"
VENV=${VENV:-$IMV_DATA/video_to_data/pipelines/venv}
pixi exec uv venv --python 3.12 --managed-python "$VENV"
pixi exec uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -r "$(dirname "$0")/requirements.lock.txt"
"$VENV/bin/python" -c "import mujoco, torch; print('torch', torch.__version__, 'mujoco', mujoco.__version__)"
