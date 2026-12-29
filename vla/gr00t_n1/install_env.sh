#!/usr/bin/env bash
# Install the GR00T N1 lesson: upstream code, Python environment, model weights, data.
#
#   1. $G/Isaac-GR00T   NVIDIA/Isaac-GR00T at tag n1-release (commit 755876a), a clone of its own.
#   2. $G/venv          uv environment from vla/gr00t_n1/env/uv.lock: Python 3.10, torch 2.5.1 (CUDA 12.4),
#                       flash-attn 2.7.1.post4 (prebuilt wheel). A .pth file puts the clone on the import path.
#   3. $G/models, $G/data, $G/MANIFEST.json   GR00T-N1-2B and CanSort at pinned revisions (fetch.py).
#
# G = ${GR00T_N1_ROOT:-$IMV_DATA/gr00t_n1}. Run from the repository root on a machine with internet:
#   bash vla/gr00t_n1/install_env.sh
# A Hugging Face token is optional (both repositories are public); fetch.py reads HF_TOKEN if it is set.
# Run it again at any time: each step checks its pin first.
set -uo pipefail

REPO=$(git rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
G=${GR00T_N1_ROOT:-$IMV_DATA/gr00t_n1}
mkdir -p "$G/logs" || exit 1
PIN=$(sed -n 's/^UPSTREAM_COMMIT = "\([0-9a-f]*\)"/\1/p' vla/gr00t_n1/pins.py)
URL=$(sed -n 's/^UPSTREAM_URL = "\(.*\)"/\1/p' vla/gr00t_n1/pins.py)

echo "[install] 1/3 Isaac-GR00T $PIN -> $G/Isaac-GR00T"
SRC=$G/Isaac-GR00T
if [[ ! -d $SRC/.git ]]; then
    # Only one GIF of the repository is in Git LFS; the lesson needs none of the LFS files.
    GIT_LFS_SKIP_SMUDGE=1 git clone -q --filter=blob:none --no-checkout "$URL" "$SRC" || exit 1
fi
if [[ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" != "$PIN" ]]; then
    git -C "$SRC" cat-file -e "$PIN^{commit}" 2>/dev/null || git -C "$SRC" fetch -q origin "$PIN" || exit 1
    GIT_LFS_SKIP_SMUDGE=1 git -C "$SRC" -c advice.detachedHead=false checkout -q "$PIN" || exit 1
fi
[[ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ]] || {
    echo "[install] $SRC has local changes; the lesson runs upstream code unchanged" >&2; exit 2; }

echo "[install] 2/3 Python environment -> $G/venv"
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$G/uv_python
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)
UV_PROJECT_ENVIRONMENT=$G/venv "${UV[@]}" sync --frozen --managed-python --python 3.10 \
    --project vla/gr00t_n1/env > "$G/logs/install_venv.log" 2>&1 \
    || { tail -20 "$G/logs/install_venv.log" >&2; exit 1; }
SITE=$("$G/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') || exit 1
echo "$SRC" > "$SITE/gr00t_n1_upstream.pth"
"${UV[@]}" pip freeze --python "$G/venv/bin/python" > "$G/logs/freeze_venv.txt" 2>/dev/null

echo "[install] 3/3 GR00T-N1-2B, CanSort, splits -> $G"
PYTHONNOUSERSITE=1 PYTHONPATH=$REPO HF_HUB_DISABLE_TELEMETRY=1 "$G/venv/bin/python" -m vla.gr00t_n1.fetch \
    > "$G/logs/fetch.log" 2>&1 || { tail -20 "$G/logs/fetch.log" >&2; exit 1; }
echo "[install] done: $G/MANIFEST.json"
