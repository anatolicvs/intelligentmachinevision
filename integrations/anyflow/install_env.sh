#!/bin/bash
# Create the Python environment of the AnyFlow 2.0 inference path and download the weights.
# Upstream code: the git submodule third_party/AnyFlow (NVlabs/AnyFlow at 4574824, Apache-2.0).
# Run from the repository root, on a machine with internet. Tools: pixi (it gives uv), git.
#
#   bash integrations/anyflow/install_env.sh          # venv from the lock file, then check
#   bash integrations/anyflow/install_env.sh check    # only check the venv against the lock file
#   bash integrations/anyflow/install_env.sh fetch    # download the weights at pinned revisions (85 GB)
#   bash integrations/anyflow/install_env.sh lock     # resolve requirements-anyflow.in again and write the lock file
#
# Variables:
#   ANYFLOW_HOME           folder for the venv, the weights and the runs. Default $IMV_DATA/anyflow.
#   UV_CACHE_DIR           default $ANYFLOW_HOME/uv_cache
#   UV_PYTHON_INSTALL_DIR  default $ANYFLOW_HOME/uv_python
#   HF_TOKEN               optional. No repository of "fetch" is gated.
#
# Result in $ANYFLOW_HOME:
#   venv/                                        Python 3.12 with the pins of requirements-anyflow.lock.txt
#   models/Wan2.1-T2V-14B-Diffusers/             base model and teacher, Apache-2.0, 80.4 GB
#   models/AnyFlow2-LoRA-Collections/Wan2.1-T2V-14B/  AnyFlow 2.0 4-step LoRA, Apache-2.0, 2.5 GB
#   models/CLIP-ViT-H-14-laion2B-s32B-b79K/      OpenCLIP model of the quality proxy, MIT, 3.9 GB
#   models/REVISIONS.json                        repository, revision and file list of each download
#
# Differences from the upstream install (third_party/AnyFlow/AnyFlow2.0/README.md, "Setup Environment"):
# uv and Python 3.12 in place of conda and Python 3.11, the versions of the Space requirements, PyTorch for CUDA 13.0.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
# shellcheck source=tools/env.sh
source "$REPO/tools/env.sh"
ANYFLOW_HOME=${ANYFLOW_HOME:-$IMV_DATA/anyflow}
PY_VERSION=3.12
TORCH_BACKEND=cu130
WAN_REPO=Wan-AI/Wan2.1-T2V-14B-Diffusers
WAN_REVISION=38ec498cb3208fb688890f8cc7e94ede2cbd7f68
LORA_REPO=dc-ai/AnyFlow2-LoRA-Collections
LORA_REVISION=273d88cba29b9a7d66d101cbce17f615070ffe76
CLIP_REPO=laion/CLIP-ViT-H-14-laion2B-s32B-b79K
CLIP_REVISION=1c2b8495b28150b8a4922ee1c8edee224c284c0c
REQ=$HERE/requirements-anyflow.in
LOCK=$HERE/requirements-anyflow.lock.txt
PY=$ANYFLOW_HOME/venv/bin/python
MODELS=$ANYFLOW_HOME/models

# Stop when ANYFLOW_HOME is inside a git work tree: weights and videos must stay out of git.
probe=$ANYFLOW_HOME
while [[ ! -e $probe ]]; do probe=$(dirname "$probe"); done
if top=$(git -C "$probe" rev-parse --show-toplevel 2>/dev/null); then
  echo "[anyflow_env] ANYFLOW_HOME=$ANYFLOW_HOME is inside the git work tree $top. Set it to a folder outside git." >&2
  exit 2
fi
mkdir -p "$ANYFLOW_HOME"
export UV_LINK_MODE=copy
export UV_CACHE_DIR=${UV_CACHE_DIR:-$ANYFLOW_HOME/uv_cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$ANYFLOW_HOME/uv_python}
export HF_HOME=$ANYFLOW_HOME/hf_home
export HF_HUB_DISABLE_XET=1   # plain HTTPS downloads: they continue after a break
uv() { pixi exec uv "$@"; }

check() {
  [[ -x $PY ]] || { echo "[anyflow_env] no venv in $ANYFLOW_HOME/venv: run the script without an argument" >&2; return 1; }
  if ! diff <(uv pip freeze --python "$PY" | sort) <(grep -v '^ *#' "$LOCK" | grep -v '^ *$' | grep -v '^--' | sort) >/dev/null; then
    echo "[anyflow_env] the venv differs from $LOCK" >&2
    return 1
  fi
  "$PY" - <<'EOF'
import importlib.metadata as md
import torch
names = ("torch", "torchvision", "diffusers", "transformers", "peft", "accelerate", "open_clip_torch", "numpy")
print("[anyflow_env] " + ", ".join(f"{n} {md.version(n)}" for n in names))
print(f"[anyflow_env] torch CUDA build {torch.version.cuda}, GPU visible: {torch.cuda.is_available()}")
EOF
}

fetch_one() {  # repository, revision, local folder, then the files to fetch (none: the whole repository)
  local repo=$1 rev=$2 dir=$3
  shift 3
  "$ANYFLOW_HOME/venv/bin/hf" download "$repo" "$@" --revision "$rev" --local-dir "$dir" >/dev/null
  du -sh "$dir" | sed 's/^/[anyflow_env] /'
}

case "${1:-install}" in
  lock)
    uv pip compile --python-version "$PY_VERSION" --python-platform x86_64-manylinux_2_34 \
      --torch-backend "$TORCH_BACKEND" "$REQ" -o "$LOCK" --no-header
    echo "[anyflow_env] wrote $LOCK: $(grep -c '==' "$LOCK") pins"
    ;;
  install)
    START=$(date +%s)
    uv venv --clear --managed-python --python "$PY_VERSION" "$ANYFLOW_HOME/venv"
    uv pip sync --python "$PY" --torch-backend "$TORCH_BACKEND" "$LOCK"
    echo "[anyflow_env] install: $(( $(date +%s) - START )) s"
    du -sh "$ANYFLOW_HOME/venv" | sed 's/^/[anyflow_env] /'
    check
    ;;
  check)
    check
    ;;
  fetch)
    [[ -x $ANYFLOW_HOME/venv/bin/hf ]] || { echo "[anyflow_env] run the install first: it brings the hf command" >&2; exit 1; }
    START=$(date +%s)
    fetch_one "$WAN_REPO" "$WAN_REVISION" "$MODELS/Wan2.1-T2V-14B-Diffusers"
    fetch_one "$LORA_REPO" "$LORA_REVISION" "$MODELS/AnyFlow2-LoRA-Collections" \
      Wan2.1-T2V-14B/AnyFlow2-Wan2.1-T2V-14B-4step.pt Wan2.1-T2V-14B/inference.yml LICENSE README.md
    fetch_one "$CLIP_REPO" "$CLIP_REVISION" "$MODELS/CLIP-ViT-H-14-laion2B-s32B-b79K" \
      open_clip_model.safetensors open_clip_config.json README.md
    "$PY" - "$MODELS" <<EOF
import json, pathlib, sys
models = pathlib.Path(sys.argv[1])
pins = {
    "Wan2.1-T2V-14B-Diffusers": ("$WAN_REPO", "$WAN_REVISION"),
    "AnyFlow2-LoRA-Collections": ("$LORA_REPO", "$LORA_REVISION"),
    "CLIP-ViT-H-14-laion2B-s32B-b79K": ("$CLIP_REPO", "$CLIP_REVISION"),
}
out = {}
for folder, (repo, rev) in pins.items():
    files = sorted(str(p.relative_to(models / folder)) for p in (models / folder).rglob("*") if p.is_file() and ".cache" not in p.parts)
    out[folder] = {"repo": repo, "revision": rev, "files": files}
(models / "REVISIONS.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"[anyflow_env] wrote {models / 'REVISIONS.json'}")
EOF
    echo "[anyflow_env] fetch: $(( $(date +%s) - START )) s"
    ;;
  *)
    echo "usage: bash integrations/anyflow/install_env.sh [install|check|fetch|lock]" >&2
    exit 2
    ;;
esac
