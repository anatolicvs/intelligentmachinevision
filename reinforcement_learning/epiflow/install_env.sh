#!/usr/bin/env bash
# Builds the two Python environments of the EpiFlow lesson outside the repository. Run it one time on a
# machine with internet, from the repository root:
#
#   git clone https://github.com/tau-intelligence/EpiFlow.git third_party/EpiFlow     # plain clone, no submodule
#   bash reinforcement_learning/epiflow/install_env.sh
#
# What it writes, all under $EPIFLOW_ROOT (default $IMV_DATA/epiflow):
#   src/            `git archive` of third_party/EpiFlow at the pinned commit (the clone stays clean).
#                   It holds the Boat data file data/boat-1M_mix.hdf5. Upstream has no license: keep it local.
#   venv_upstream/  CPython 3.9 (uv-managed) with env/upstream_pins.txt: jax[cuda12] 0.4.30, flax 0.8.2, ...
#   venv_ours/      CPython 3.12 (uv-managed) with env/ours_pins.txt: torch 2.15.0 (CUDA 13.2 wheels), mujoco, onnx
#   uv_python/, uv_cache/
#
# The script accepts no license on your behalf and downloads no data set.
set -uo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
UPSTREAM_COMMIT=099bda2f4243d8975e696551c9c8ad9ecf0def77
E=${EPIFLOW_ROOT:-$IMV_DATA/epiflow}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$E/uv_cache}
export UV_PYTHON_INSTALL_DIR=$E/uv_python
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)
PINS=reinforcement_learning/epiflow/env
mkdir -p "$E/logs" || exit 1

step() { echo "[install] $(date +%H:%M:%S) $*"; }

step "1/3 upstream source $UPSTREAM_COMMIT -> $E/src"
git -C third_party/EpiFlow cat-file -e "$UPSTREAM_COMMIT^{commit}" 2>/dev/null \
    || { echo "[install] third_party/EpiFlow does not hold commit $UPSTREAM_COMMIT" >&2; exit 2; }
if [[ "$(cat "$E/src/.commit" 2>/dev/null)" != "$UPSTREAM_COMMIT" ]]; then
    rm -rf "$E/src.part" && mkdir -p "$E/src.part" || exit 1
    git -C third_party/EpiFlow archive "$UPSTREAM_COMMIT" | tar -x -C "$E/src.part" || exit 1
    rm -rf "$E/src" && mv "$E/src.part" "$E/src" && echo "$UPSTREAM_COMMIT" >"$E/src/.commit" || exit 1
fi

step "2/3 upstream environment -> $E/venv_upstream"
if [[ ! -x $E/venv_upstream/bin/python ]]; then
    "${UV[@]}" venv --python 3.9 --python-preference only-managed "$E/venv_upstream" >"$E/logs/install.log" 2>&1 || exit 1
fi
"${UV[@]}" pip install --python "$E/venv_upstream/bin/python" -r "$PINS/upstream_pins.txt" \
    >>"$E/logs/install.log" 2>&1 || { tail -20 "$E/logs/install.log" >&2; exit 1; }

step "3/3 our environment -> $E/venv_ours"
if [[ ! -x $E/venv_ours/bin/python ]]; then
    "${UV[@]}" venv --python 3.12 --python-preference only-managed "$E/venv_ours" >>"$E/logs/install.log" 2>&1 || exit 1
fi
"${UV[@]}" pip install --python "$E/venv_ours/bin/python" -r "$PINS/ours_pins.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match \
    >>"$E/logs/install.log" 2>&1 || { tail -20 "$E/logs/install.log" >&2; exit 1; }

"$E/venv_upstream/bin/python" -c "import jax, flax; print('[install] upstream: jax', jax.__version__, 'flax', flax.__version__)"
"$E/venv_ours/bin/python" -c "import torch, mujoco; print('[install] ours: torch', torch.__version__, 'mujoco', mujoco.__version__)"
step "done"
