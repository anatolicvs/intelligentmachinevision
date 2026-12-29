#!/usr/bin/env bash
# Builds the environment of reinforcement_learning/post_training/ outside the repository and downloads the pinned
# models and datasets. Run it one time on a machine with internet, from the repository root:
#
#   git submodule update --init third_party/post-training-cookbook
#   bash reinforcement_learning/post_training/install_env.sh
#
# What it writes, all under $PT_ROOT (default $IMV_DATA/post_training):
#   cookbook/   `git archive` of third_party/post-training-cookbook at the pinned commit
#   venv/       uv environment from env/uv.lock: CPython 3.12, torch 2.14.0, vLLM 0.35.0, peft, together
#   uv_python/  the CPython that uv downloads
#   hf_home/    the models and datasets of pins.py, each at a fixed revision
#   venv_freeze.txt
#
# No Together account and no API key is necessary. The script accepts no license on your behalf: it stops if a
# Hugging Face repository is gated. A Hugging Face token is optional (~/.config/hf/token.env, variable HF_TOKEN).
set -uo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
LESSON=$REPO/reinforcement_learning/post_training
ROOT=${PT_ROOT:-$IMV_DATA/post_training}
COOKBOOK_COMMIT=2c14662349b2487a4f369ee4176f2729a9e989d8      # main on 2026-12-16
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache} UV_PYTHON_INSTALL_DIR=$ROOT/uv_python UV_HTTP_TIMEOUT=300
export HF_HOME=$ROOT/hf_home PYTHONNOUSERSITE=1
unset PYTHONPATH
mkdir -p "$ROOT/logs" || exit 1
if [[ -f $HOME/.config/hf/token.env ]]; then set -a; source "$HOME/.config/hf/token.env"; set +a; fi

echo "[install] 1/3 cookbook $COOKBOOK_COMMIT -> $ROOT/cookbook"
SUB=$REPO/third_party/post-training-cookbook
git -C "$SUB" cat-file -e "$COOKBOOK_COMMIT^{commit}" 2>/dev/null \
    || { echo "[install] $SUB does not hold commit $COOKBOOK_COMMIT: git submodule update --init" >&2; exit 2; }
if [[ "$(cat "$ROOT/cookbook/.commit" 2>/dev/null)" != "$COOKBOOK_COMMIT" ]]; then
    rm -rf "$ROOT/cookbook.part" && mkdir -p "$ROOT/cookbook.part" || exit 1
    git -C "$SUB" archive "$COOKBOOK_COMMIT" | tar -x -C "$ROOT/cookbook.part" || exit 1
    rm -rf "$ROOT/cookbook" && mv "$ROOT/cookbook.part" "$ROOT/cookbook" || exit 1
    echo "$COOKBOOK_COMMIT" >"$ROOT/cookbook/.commit"
fi

echo "[install] 2/3 locked environment -> $ROOT/venv"
UV_PROJECT_ENVIRONMENT=$ROOT/venv pixi exec uv sync --frozen --managed-python --python 3.12 \
    --project "$LESSON/env" >"$ROOT/logs/install_venv.log" 2>&1 || { tail -20 "$ROOT/logs/install_venv.log" >&2; exit 1; }
pixi exec uv pip freeze --python "$ROOT/venv/bin/python" >"$ROOT/venv_freeze.txt"

echo "[install] 3/3 models and datasets of pins.py -> $ROOT/hf_home"
"$ROOT/venv/bin/python" "$LESSON/pins.py" download || exit 1
echo "[install] done"
