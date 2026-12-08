#!/bin/bash
# Create the Python environment of the official CompVLA code (third_party/CompVLA) and fetch its start weights.
# Upstream: compvla/CompVLA at 8393e22, built on LeRobot v0.4.3 (third_party/CompVLA/README.md:12).
# Run from the repository root, on a node with internet. Tools: pixi (it gives uv), git.
#
#   bash integrations/compvla/install_env.sh            # venv from the lock file, then check
#   bash integrations/compvla/install_env.sh check      # only check the venv against the lock file
#   bash integrations/compvla/install_env.sh fetch      # download the start weights lerobot/pi0_base (14.0 GB)
#   bash integrations/compvla/install_env.sh tokenizer  # download the gated PaliGemma tokenizer (needs HF_TOKEN)
#   bash integrations/compvla/install_env.sh lock       # resolve requirements-compvla.in again and write the lock file
#
# Variables:
#   COMPVLA_HOME           folder for the venv, weights, data sets and training runs. Default $IMV_DATA/compvla.
#   UV_CACHE_DIR           default $COMPVLA_HOME/uv_cache
#   UV_PYTHON_INSTALL_DIR  default $COMPVLA_HOME/uv_python
#   HF_TOKEN               Hugging Face token, for "tokenizer" only. Your account must have access to
#                          google/paligemma-3b-pt-224: open the model page, accept the Gemma license.
#                          A fine-grained token also needs "Read access to contents of all public gated repos".
#
# Result in $COMPVLA_HOME:
#   venv/             Python 3.11 with the pins of requirements-compvla.lock.txt (LeRobot v0.4.3, PyTorch, SciPy)
#   checkpoints/pi0/  lerobot/pi0_base at revision 26b99b9 (README.md:47-50 of the upstream code names this revision)
#   hf_home/          Hugging Face cache with the PaliGemma tokenizer
#
# Differences from the upstream install (README.md:14-33): uv and Python 3.11 in place of conda, and no FFmpeg package.
# The training reads the videos with PyAV, which brings its own FFmpeg libraries.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
# shellcheck source=tools/env.sh
source "$REPO/tools/env.sh"
COMPVLA_HOME=${COMPVLA_HOME:-$IMV_DATA/compvla}
PY_VERSION=3.11
PI0_REPO=lerobot/pi0_base
PI0_REVISION=26b99b9439acb1e352439e34ee9c67af0d76efa3
TOKENIZER_REPO=google/paligemma-3b-pt-224
REQ=$HERE/requirements-compvla.in
LOCK=$HERE/requirements-compvla.lock.txt
PY=$COMPVLA_HOME/venv/bin/python

# Stop when COMPVLA_HOME is inside a git work tree: weights and data must stay out of git.
probe=$COMPVLA_HOME
while [[ ! -e $probe ]]; do probe=$(dirname "$probe"); done
if top=$(git -C "$probe" rev-parse --show-toplevel 2>/dev/null); then
  echo "[compvla_env] COMPVLA_HOME=$COMPVLA_HOME is inside the git work tree $top. Set it to a folder outside git." >&2
  exit 2
fi
mkdir -p "$COMPVLA_HOME"
export UV_LINK_MODE=copy
export UV_CACHE_DIR=${UV_CACHE_DIR:-$COMPVLA_HOME/uv_cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$COMPVLA_HOME/uv_python}
export HF_HOME=$COMPVLA_HOME/hf_home
export HF_HUB_DISABLE_XET=1   # plain HTTPS downloads: they continue after a break
uv() { pixi exec uv "$@"; }

check() {
  [[ -x $PY ]] || { echo "[compvla_env] no venv in $COMPVLA_HOME/venv: run the script without an argument" >&2; return 1; }
  if ! diff <(uv pip freeze --python "$PY" | sed 's/ @ .*@/ @ /' | sort) <(grep -v '^ *#' "$LOCK" | grep -v '^ *$' | sed 's/ @ .*@/ @ /' | sort) >/dev/null; then
    echo "[compvla_env] the venv differs from $LOCK" >&2
    return 1
  fi
  "$PY" - <<'EOF'
import importlib.metadata as md
import torch
names = ("lerobot", "torch", "torchvision", "transformers", "accelerate", "av", "scipy", "numpy", "pandas")
print("[compvla_env] " + ", ".join(f"{n} {md.version(n)}" for n in names))
print(f"[compvla_env] torch CUDA build {torch.version.cuda}, GPU visible: {torch.cuda.is_available()}")
EOF
}

case "${1:-install}" in
  lock)
    uv pip compile --python-version "$PY_VERSION" --python-platform x86_64-manylinux_2_34 "$REQ" -o "$LOCK" --no-header
    echo "[compvla_env] wrote $LOCK: $(grep -c '==\| @ ' "$LOCK") pins"
    ;;
  install)
    START=$(date +%s)
    uv venv --clear --managed-python --python "$PY_VERSION" "$COMPVLA_HOME/venv"
    uv pip sync --python "$PY" "$LOCK"
    echo "[compvla_env] install: $(( $(date +%s) - START )) s"
    du -sh "$COMPVLA_HOME/venv" | sed 's/^/[compvla_env] /'
    check
    ;;
  check)
    check
    ;;
  fetch)
    "$COMPVLA_HOME/venv/bin/hf" download "$PI0_REPO" --revision "$PI0_REVISION" --local-dir "$COMPVLA_HOME/checkpoints/pi0"
    du -sh "$COMPVLA_HOME/checkpoints/pi0" | sed 's/^/[compvla_env] /'
    ;;
  tokenizer)
    if [[ -z ${HF_TOKEN:-} ]]; then
      echo "[compvla_env] set HF_TOKEN first. The tokenizer repository $TOKENIZER_REPO is gated." >&2
      exit 2
    fi
    "$COMPVLA_HOME/venv/bin/hf" download "$TOKENIZER_REPO" --include "tokenizer*" "special_tokens_map.json" "added_tokens.json"
    "$PY" -c "from transformers import AutoTokenizer; t = AutoTokenizer.from_pretrained('$TOKENIZER_REPO'); print('[compvla_env] tokenizer loads:', len(t), 'tokens')"
    ;;
  *)
    echo "usage: bash integrations/compvla/install_env.sh [install|check|fetch|tokenizer|lock]" >&2
    exit 2
    ;;
esac
