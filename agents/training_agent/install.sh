#!/usr/bin/env bash
# Get everything for the lesson: the Python packages, the demonstrations and the language model (56 GB). About 15 minutes.
#
#   bash agents/training_agent/install.sh
#
# Everything goes to $TRAINING_AGENT_HOME (default $IMV_DATA/training_agent). Needs pixi and the internet, but no GPU.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
home=${TRAINING_AGENT_HOME:-$IMV_DATA/training_agent}
mkdir -p "$home"
uv() { env -u PYTHONPATH UV_PYTHON_INSTALL_DIR="$home/python" pixi exec uv "$@"; }

echo "[install] 1/3 Python packages"
[[ -x $home/venv/bin/python ]] || uv venv --quiet --python 3.12 "$home/venv"
uv pip sync --quiet --python "$home/venv/bin/python" "$here/requirements.txt"

echo "[install] 2/3 the 206 demonstrations (Apache-2.0)"
data=https://huggingface.co/datasets/lerobot/pusht_keypoints/resolve/main/data/chunk-000/file-000.parquet
[[ -f $home/pusht_keypoints.parquet ]] || { curl -sSfL -o "$home/part" "$data" && mv "$home/part" "$home/pusht_keypoints.parquet"; }

echo "[install] 3/3 the language model Qwen3.8-27B (Apache-2.0)"
"$home/venv/bin/hf" download --quiet Qwen/Qwen3.8-27B --local-dir "$home/models/Qwen3.8-27B" > /dev/null
echo "[install] done: $home"
