#!/usr/bin/env bash
# Install the pinned environment of the diffusion PushT Rerun lesson (ours) and export the LeRobot fork.
#
#   1. $DPR/venv        uv environment from env/uv.lock: CPython 3.10, torch 2.3.1, rerun-sdk 0.17.0.
#   2. $DPR/src         the files lerobot/, pyproject.toml, poetry.lock, LICENSE and README.md of the commit that
#                       this repository records for third_party/lerobot-rerun-train-viz (git archive).
#   3. $DPR/ENV_MANIFEST.json   the commit, the digest of the exported code, the lock hash, the Python version.
#
# DPR = ${DIFFUSION_PUSHT_ROOT:-$IMV_DATA/diffusion_pusht_rerun}. Run from the repository root on a machine with
# internet:
#   bash imitation_learning/diffusion_pusht_rerun/install_env.sh
# Run it again at any time: it changes only what differs from the pins. It never moves the HEAD of the submodule:
# git archive reads the commit from the object store of the submodule.
set -uo pipefail

REPO=$(git rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
LESSON=imitation_learning/diffusion_pusht_rerun
DPR=${DIFFUSION_PUSHT_ROOT:-$IMV_DATA/diffusion_pusht_rerun}
mkdir -p "$DPR/logs" || exit 1

PIN=$(sed -n 's/^FORK_COMMIT = "\([0-9a-f]*\)"/\1/p' $LESSON/pins.py)
DIGEST=$(sed -n 's/^FORK_LEROBOT_TREE_SHA256 = "\([0-9a-f]*\)"/\1/p' $LESSON/pins.py)
REC=$(git ls-tree HEAD third_party/lerobot-rerun-train-viz | awk '{print $3}')
[[ -n $PIN && $PIN == "$REC" ]] || {
    echo "[install] pins.py FORK_COMMIT=$PIN but the repository records $REC" >&2; exit 2; }
git -C third_party/lerobot-rerun-train-viz cat-file -e "$PIN^{commit}" 2> /dev/null || {
    echo "[install] the submodule third_party/lerobot-rerun-train-viz does not hold commit $PIN" >&2; exit 2; }

# uv runs through pixi. The Python interpreter and the package cache go to the data folder.
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$DPR/uv_python
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)

echo "[install] 1/3 lesson environment -> $DPR/venv"
UV_PROJECT_ENVIRONMENT=$DPR/venv "${UV[@]}" sync --frozen --managed-python --python 3.10 --project $LESSON/env \
    > "$DPR/logs/install_venv.log" 2>&1 || { tail -20 "$DPR/logs/install_venv.log" >&2; exit 1; }
PY=$DPR/venv/bin/python

echo "[install] 2/3 LeRobot fork $PIN -> $DPR/src"
SRC=$DPR/src
if [[ "$(cat "$SRC/.commit" 2> /dev/null)" != "$PIN" ]]; then
    rm -rf "$SRC.part" && mkdir -p "$SRC.part" || exit 1
    # Only these paths: tests/data of the fork holds Git LFS files, and the runs do not need them.
    GIT_LFS_SKIP_SMUDGE=1 git -C third_party/lerobot-rerun-train-viz archive "$PIN" \
        lerobot pyproject.toml poetry.lock LICENSE README.md | tar -x -C "$SRC.part" || exit 1
    rm -rf "$SRC" && mv "$SRC.part" "$SRC" && echo "$PIN" > "$SRC/.commit" || exit 1
fi
GOT=$(PYTHONNOUSERSITE=1 "$PY" -c "import sys; sys.path.insert(0, '$LESSON'); import pins; print(pins.tree_digest('$SRC/lerobot'))")
[[ $GOT == "$DIGEST" ]] || { echo "[install] digest of $SRC/lerobot is $GOT, pins.py says $DIGEST" >&2; exit 3; }

echo "[install] 3/3 check the imports and write the manifest"
VERSIONS=$(cd "$DPR" && PYTHONNOUSERSITE=1 PYTHONPATH=$SRC "$PY" -c "
import json, sys, torch, rerun, diffusers, datasets, huggingface_hub, gym_pusht, numpy
from importlib.metadata import version
import lerobot.scripts.train, lerobot.scripts.eval
print(json.dumps({'python': sys.version.split()[0], 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
                  'rerun_sdk': version('rerun-sdk'), 'diffusers': diffusers.__version__, 'datasets': datasets.__version__,
                  'huggingface_hub': huggingface_hub.__version__, 'numpy': numpy.__version__}))
") || exit 1
{
    echo "{"
    echo " \"fork_commit\": \"$PIN\","
    echo " \"fork_lerobot_tree_sha256\": \"$GOT\","
    echo " \"uv_lock_sha256\": \"$(sha256sum $LESSON/env/uv.lock | cut -d' ' -f1)\","
    echo " \"pyproject_sha256\": \"$(sha256sum $LESSON/env/pyproject.toml | cut -d' ' -f1)\","
    echo " \"versions\": $VERSIONS"
    echo "}"
} > "$DPR/ENV_MANIFEST.json"
"${UV[@]}" pip freeze --python "$PY" > "$DPR/logs/freeze_venv.txt" 2> /dev/null
echo "[install] done: $DPR/ENV_MANIFEST.json"
cat "$DPR/ENV_MANIFEST.json"
