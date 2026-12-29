#!/usr/bin/env bash
# Builds the environment of the OpenRLHF lesson outside the repository and downloads the models and the data.
# Run it one time on a machine with internet, from the repository root:
#
#   bash reinforcement_learning/openrlhf/install_env.sh
#
# What it writes, all under $OPENRLHF_ROOT (default $IMV_DATA/openrlhf):
#   src/               `git archive` of third_party/OpenRLHF at the pinned commit (the clone stays clean), plus
#                      our patches in patches/ (README, section 13, row 13)
#   venv/              uv environment from reinforcement_learning/openrlhf/env/uv.lock: CPython 3.12, torch 2.14.0+cu130,
#                      vllm 0.34.0, deepspeed 0.20.1, transformers 5.22.2, ray 2.59.0; then openrlhf 0.12.0 from src/
#                      with --no-deps
#   toolenv/           pixi environment with the CUDA 13.0 compiler (env/toolenv.pixi.toml and .lock)
#   torch_extensions/  the FusedAdam op of DeepSpeed, built once for compute capability 8.0, 8.9 and 9.0
#   hf_home/           models, data set and the FlashAttention 2 kernel (fetch.py), pins.json
#   data/              the cut of the preference data (prepare_data.py)
#   venv_freeze.txt
#
# The script accepts no license on your behalf. fetch.py stops if a Hugging Face repository is gated.
# The NVIDIA driver of the GPU nodes must support CUDA 13.0 (driver 580 or newer).
set -uo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
UPSTREAM_COMMIT=83b31eca3a5cf17afb46263cb33d518f519cffb9
ROOT=${OPENRLHF_ROOT:-$IMV_DATA/openrlhf}
LESSON=$REPO/reinforcement_learning/openrlhf
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export OPENRLHF_ROOT=$ROOT HF_HOME=$ROOT/hf_home PYTHONNOUSERSITE=1
unset PYTHONPATH
UV=(pixi exec uv)
mkdir -p "$ROOT/logs" || exit 1
step() { echo "[install] $(date +%H:%M:%S) $*"; }

step "1/7 upstream source $UPSTREAM_COMMIT -> $ROOT/src"
git -C third_party/OpenRLHF cat-file -e "$UPSTREAM_COMMIT^{commit}" 2>/dev/null \
    || { echo "[install] third_party/OpenRLHF does not hold commit $UPSTREAM_COMMIT" >&2; exit 2; }
STAMP="$UPSTREAM_COMMIT patches $(cat "$LESSON"/patches/*.patch | sha256sum | cut -c1-16)"
if [[ "$(cat "$ROOT/src/.commit" 2>/dev/null)" != "$STAMP" ]]; then
    rm -rf "$ROOT/src.part" && mkdir -p "$ROOT/src.part" || exit 1
    git -C third_party/OpenRLHF archive "$UPSTREAM_COMMIT" | tar -x -C "$ROOT/src.part" || exit 1
    for P in "$LESSON"/patches/*.patch; do
        patch -d "$ROOT/src.part" -p1 --forward --quiet <"$P" || { echo "[install] patch failed: $P" >&2; exit 1; }
    done
    rm -rf "$ROOT/src" && mv "$ROOT/src.part" "$ROOT/src" && echo "$STAMP" >"$ROOT/src/.commit" || exit 1
fi

step "2/7 locked environment -> $ROOT/venv"
UV_PROJECT_ENVIRONMENT=$ROOT/venv "${UV[@]}" sync --frozen --managed-python --python 3.12 --inexact \
    --project "$LESSON/env" >"$ROOT/logs/install_venv.log" 2>&1 || { tail -20 "$ROOT/logs/install_venv.log" >&2; exit 1; }
PY=$ROOT/venv/bin/python

step "3/7 openrlhf 0.12.0 from the patched upstream source, without its dependency list"
"${UV[@]}" pip install --python "$PY" --no-deps --reinstall-package openrlhf "$ROOT/src" >>"$ROOT/logs/install_venv.log" 2>&1 \
    || { tail -20 "$ROOT/logs/install_venv.log" >&2; exit 1; }
"${UV[@]}" pip freeze --python "$PY" >"$ROOT/venv_freeze.txt"

step "4/7 CUDA 13.0 compiler (pixi) -> $ROOT/toolenv"
mkdir -p "$ROOT/toolenv" && cp "$LESSON/env/toolenv.pixi.toml" "$ROOT/toolenv/pixi.toml" \
    && cp "$LESSON/env/toolenv.pixi.lock" "$ROOT/toolenv/pixi.lock" || exit 1
(cd "$ROOT/toolenv" && pixi install --frozen) || exit 1
T=$ROOT/toolenv/.pixi/envs/default

step "5/7 DeepSpeed FusedAdam op -> $ROOT/torch_extensions (no GPU needed)"
PATH=$T/bin:$PATH CUDA_HOME=$T CPATH=$T/targets/x86_64-linux/include TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0" \
    TORCH_EXTENSIONS_DIR=$ROOT/torch_extensions MAX_JOBS=16 \
    "$PY" -c "from deepspeed.ops.op_builder import FusedAdamBuilder; FusedAdamBuilder().load(verbose=False); print('FusedAdam ok')" \
    || exit 1

step "6/7 models, data set, FlashAttention 2 kernel (public, not gated)"
"$PY" "$LESSON/fetch.py" || exit 1

step "7/7 data files"
"$PY" "$LESSON/prepare_data.py" || exit 1
step "done"
