#!/bin/bash
# Create the Python environment of cosmos-framework on Maxwell (ours). No Docker, no sudo.
# Run one time on a node with internet (login node or max-wng*).
#
#   bash integrations/cosmos3/install_env.sh
#
# It runs the command of third_party/cosmos-framework/docs/setup.md:173 with three changes:
#   1. uv is `pixi exec --spec uv==0.11.29 uv` (pyproject.toml:354 needs this exact version),
#   2. --frozen: uv reads uv.lock and does not write it,
#   3. UV_PROJECT_ENVIRONMENT: the environment is in the group data directory, not in the submodule.
# It adds --group=policy-server (pyproject.toml:331-334, the WebSocket policy server).
#
# Variables (all have defaults in env.sh):
#   COSMOS_ROOT         target root. Default /data/dust/group/it/crystalsfirst/aytac/cosmos
#   COSMOS_CUDA_GROUP   cu130-train (default, torch 2.10.0 + CUDA 13.0) or cu128-train
#
# The script ends with three checks: package versions, the glibc audit of all shared objects
# (glibc_audit.py), and `git status` of the submodule (must stay clean).

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /etc/profile.d/modules.sh
module load maxwell pixi
# shellcheck source=integrations/cosmos3/env.sh
source "$HERE/env.sh"

mkdir -p "$COSMOS_ROOT"/{uv_cache,uv_python,hf_home,pycache,outputs,data,logs,cache}
echo "[cosmos3_env] host $(hostname), $(ldd --version | head -1)"
echo "[cosmos3_env] cosmos-framework commit $(git -C "$COSMOS_REPO" rev-parse HEAD)"
echo "[cosmos3_env] $(cosmos_uv --version), group $COSMOS_CUDA_GROUP, target $COSMOS_VENV"

cd "$COSMOS_REPO"
START=$(date +%s)
UV_PROJECT_ENVIRONMENT="$COSMOS_VENV" cosmos_uv sync --frozen --all-extras --group="$COSMOS_CUDA_GROUP" --group=policy-server
echo "[cosmos3_env] uv sync: $(( $(date +%s) - START )) s"

# The environment of the `hf` command that the framework calls for each download (hf 1.25.1,
# cosmos_framework/utils/hf_cli/pyproject.toml:10-12). --locked: uv does not write the lock file of that project.
UV_PROJECT_ENVIRONMENT="$IMAGINAIRE_HF_CLI_ENVIRONMENT" cosmos_uv run --project "$COSMOS_REPO/cosmos_framework/utils/hf_cli" \
    --locked --no-default-groups hf version

# Guard: the editable install puts the submodule root on sys.path, so every start of this Python
# imports third_party/cosmos-framework/sitecustomize.py and would write __pycache__/ into the submodule.
# This path file sends all byte code to $COSMOS_ROOT/pycache, also with `python -I` (which ignores
# PYTHONPYCACHEPREFIX). Python reads *.pth files before it imports sitecustomize.
SITE=$("$COSMOS_PY" -X pycache_prefix="$COSMOS_ROOT/pycache" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
printf 'import os, sys; sys.pycache_prefix = os.environ.get("PYTHONPYCACHEPREFIX") or %s\n' "'$COSMOS_ROOT/pycache'" \
    > "$SITE/_cosmos3_pycache_prefix.pth"
rm -rf "${COSMOS_REPO:?}/__pycache__"   # byte code of sitecustomize.py from the uv sync step, if any

# FFmpeg 7.1.5 shared libraries (LGPL build, 50 MB download, SHA-256 checked). The tool keeps FFmpeg libraries only.
python3 -I "$COSMOS3_INTEGRATION/../../vla/tools/openpi_fetch_ffmpeg.py" --root "$COSMOS_ROOT/ffmpeg7"

cd "$COSMOS_ROOT"
"$COSMOS_PY" - <<'PY'
import importlib.metadata as md
import platform
print(f"[cosmos3_env] python {platform.python_version()}")
for name in ("cosmos-framework", "torch", "torchvision", "torchcodec", "flash-attn", "flash-attn-3-nv", "natten",
             "transformer-engine", "diffusers", "transformers", "lerobot", "openpi-server", "mujoco", "numpy"):
    try:
        print(f"[cosmos3_env] {name} {md.version(name)}")
    except md.PackageNotFoundError:
        print(f"[cosmos3_env] {name} NOT INSTALLED")
PY
"$COSMOS_PY" -I "$HERE/glibc_audit.py" --site "$COSMOS_VENV" --json "$COSMOS_ROOT/logs/glibc_audit.json" || true

DIRTY=$(git -C "$COSMOS_REPO" status --porcelain --ignored | wc -l)
echo "[cosmos3_env] submodule: $DIRTY changed, new or ignored files (must be 0)"
du -sh "$COSMOS_VENV" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" 2>/dev/null | sed 's/^/[cosmos3_env] /'
echo "[cosmos3_env] done: $COSMOS_VENV"
