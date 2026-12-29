#!/usr/bin/env bash
# Install the Python environment of the RLlib lesson (ours) into $RLLIB_ROOT/venv.
#
#   RLLIB_ROOT  default $IMV_DATA/rllib: venv, uv Python, run outputs
#   NVLA        default ${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}: the MuJoCo Playground copy of the
#               Nemotron-VLA lesson (bash vla/nemotron_vla/install_env.sh makes it). Only the SO-101 task needs it.
#               Without it, this script installs the environment without the SO-101 task.
#
# Run from the repository root on a machine with internet:
#   bash reinforcement_learning/rllib/install_env.sh
# The script writes the resolved versions to reinforcement_learning/rllib/env/pins.txt.
set -uo pipefail

REPO=$(git rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
HERE=reinforcement_learning/rllib
RLLIB_ROOT=${RLLIB_ROOT:-$IMV_DATA/rllib}
NVLA=${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}
mkdir -p "$RLLIB_ROOT/logs" || exit 1

export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$RLLIB_ROOT/uv_python
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)
VENV=$RLLIB_ROOT/venv

echo "[install] 1/3 venv (CPython 3.12.16) -> $VENV"
[[ -x $VENV/bin/python ]] || "${UV[@]}" venv --managed-python --python 3.12.16 "$VENV" || exit 1

extra=()
if [[ -d $NVLA/playground_src/mujoco_playground ]]; then
    # Editable: the Playground finds the SO-101 model files in <playground_src>/../mujoco_menagerie.
    extra=(-e "$NVLA/playground_src" -e "$NVLA/playground_src/third_party/reaf_sim")
    echo "[install] SO-101 task: MuJoCo Playground from $NVLA/playground_src (commit $(cat "$NVLA/playground_src/.commit"))"
else
    echo "[install] no Playground copy in $NVLA: the SO-101 task will not import" >&2
fi

echo "[install] 2/3 packages (log: $RLLIB_ROOT/logs/install.log)"
"${UV[@]}" pip install --python "$VENV/bin/python" -r $HERE/env/requirements.in -c $HERE/env/constraints.txt \
    "${extra[@]}" --extra-index-url https://py.mujoco.org/ --extra-index-url https://pypi.nvidia.com/ \
    --index-strategy unsafe-best-match --prerelease allow --no-sources > "$RLLIB_ROOT/logs/install.log" 2>&1 \
    || { tail -30 "$RLLIB_ROOT/logs/install.log" >&2; exit 1; }

echo "[install] 3/3 pins -> $HERE/env/pins.txt"
{
    echo "# Resolved packages of the RLlib lesson environment, written by install_env.sh. Editable lines name the"
    echo "# Playground copy by its folder name only."
    "${UV[@]}" pip freeze --python "$VENV/bin/python" | sed -E "s#^-e file://.*/(playground_src.*)#-e \$NVLA/\1#"
} > $HERE/env/pins.txt
"$VENV/bin/python" -c "import ray, torch, gymnasium, mujoco; print('[install] ray', ray.__version__, 'torch', torch.__version__, 'gymnasium', gymnasium.__version__, 'mujoco', mujoco.__version__)"
