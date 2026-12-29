#!/usr/bin/env bash
# Python environment of the perception lesson (integrations/drone_mujoco/perception), one time, with internet.
#
#   bash integrations/drone_mujoco/perception/install_env.sh
#
# Creates $IMV_DATA/drone_mujoco/perception/venv with uv (through pixi) from requirements.lock.txt,
# and downloads the ImageNet ResNet-18 weights of torchvision into $IMV_DATA/drone_mujoco/perception/torch_home.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=$IMV_DATA/drone_mujoco/perception
mkdir -p "$ROOT"
cd "$ROOT"
env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv venv --python 3.12 venv
env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv pip install --python "$ROOT/venv/bin/python" \
  -r "$HERE/requirements.lock.txt"
env -u PYTHONPATH PYTHONNOUSERSITE=1 TORCH_HOME="$ROOT/torch_home" "$ROOT/venv/bin/python" -c \
  "import torchvision; torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)"
echo "environment: $ROOT/venv"
