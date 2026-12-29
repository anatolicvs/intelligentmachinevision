#!/usr/bin/env bash
# Install the pinned LeRobot 0.7 environment of the diffusion PushT lesson (ours).
#
#   1. $L07/venv               uv environment from lerobot07/env/uv.lock: CPython 3.12, lerobot 0.7.0, torch 2.15.0.
#   2. $L07/ENV_MANIFEST.json  the lock hash and the versions of lerobot, torch, CUDA, gym-pusht and more.
#
# L07 = ${LEROBOT07_ROOT:-$IMV_DATA/diffusion_pusht_rerun/lerobot07}. Run from the repository root on a machine with
# internet:
#   bash imitation_learning/diffusion_pusht_rerun/lerobot07/install_env.sh
# Run it again at any time: `uv sync --frozen` changes only what differs from the lock.
set -uo pipefail

REPO=$(git rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PART=imitation_learning/diffusion_pusht_rerun/lerobot07
L07=${LEROBOT07_ROOT:-$IMV_DATA/diffusion_pusht_rerun/lerobot07}
mkdir -p "$L07/logs" || exit 1

# uv runs through pixi. The Python interpreter goes to the data folder, the package cache to $IMV_DATA/uv_cache.
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$L07/uv_python
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)

echo "[install] 1/2 environment -> $L07/venv"
UV_PROJECT_ENVIRONMENT=$L07/venv "${UV[@]}" sync --frozen --managed-python --python 3.12 --project $PART/env \
    > "$L07/logs/install_venv.log" 2>&1 || { tail -20 "$L07/logs/install_venv.log" >&2; exit 1; }
PY=$L07/venv/bin/python

echo "[install] 2/2 check the imports and write the manifest (no GPU needed: CUDA_VISIBLE_DEVICES is empty)"
VERSIONS=$(cd "$L07" && CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 "$PY" -I -c "
import json, sys, torch, torchvision, diffusers, datasets, huggingface_hub, gymnasium, gym_pusht, numpy, av, accelerate
from importlib.metadata import version
import lerobot.scripts.lerobot_train, lerobot.scripts.lerobot_eval
from lerobot.datasets.dataset_metadata import CODEBASE_VERSION
print(json.dumps({'python': sys.version.split()[0], 'lerobot': version('lerobot'), 'codebase_version': CODEBASE_VERSION,
                  'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
                  'cudnn': torch.backends.cudnn.version(), 'torchvision': torchvision.__version__,
                  'diffusers': diffusers.__version__, 'accelerate': accelerate.__version__,
                  'datasets': datasets.__version__, 'huggingface_hub': huggingface_hub.__version__,
                  'gymnasium': gymnasium.__version__, 'gym_pusht': version('gym-pusht'), 'pymunk': version('pymunk'),
                  'av': av.__version__, 'numpy': numpy.__version__, 'tensorboard': version('tensorboard')}))
") || exit 1
{
    echo "{"
    echo " \"uv_lock_sha256\": \"$(sha256sum $PART/env/uv.lock | cut -d' ' -f1)\","
    echo " \"pyproject_sha256\": \"$(sha256sum $PART/env/pyproject.toml | cut -d' ' -f1)\","
    echo " \"versions\": $VERSIONS"
    echo "}"
} > "$L07/ENV_MANIFEST.json"
"${UV[@]}" pip freeze --python "$PY" > "$L07/logs/freeze_venv.txt" 2> /dev/null
echo "[install] done: $L07/ENV_MANIFEST.json"
cat "$L07/ENV_MANIFEST.json"
