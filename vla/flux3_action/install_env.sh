#!/usr/bin/env bash
# Install the two pinned Python environments of the FLUX 3 Action lesson.
#
#   1. $F3/venv          LeRobot path, from vla/flux3_action/env/uv.lock: torch 2.10.0 (CUDA 12.8), lerobot 0.7.0
#                        with the flux3, peft, dataset and training extras (transformers 5.22), NATTEN 0.21.6,
#                        MuJoCo 4.1.0, the gateway packages.
#   2. $F3/native/.venv  flux-action at FLUX_ACTION_COMMIT with its own uv.lock (transformers 5.16.1, as the card),
#                        plus the same NATTEN wheel. It loads the FP8r packages, which LeRobot cannot read.
#   3. $F3/menagerie     the Franka Panda model of MuJoCo Menagerie at the commit that this repository records.
#
# F3 = ${FLUX3_ACTION_ROOT:-$IMV_DATA/flux3_action}. Run from the repository root on a machine with internet:
#   bash vla/flux3_action/install_env.sh
# Run it again at any time: it changes only what differs from the pins.
set -uo pipefail

REPO=$(git rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
F3=${FLUX3_ACTION_ROOT:-$IMV_DATA/flux3_action}
mkdir -p "$F3/logs" || exit 1
FA_COMMIT=$(sed -n 's/^FLUX_ACTION_COMMIT = "\([0-9a-f]*\)"/\1/p' vla/flux3_action/pins.py)
NATTEN_SPEC=$(sed -n 's/^NATTEN_SPEC = "\(.*\)"/\1/p' vla/flux3_action/pins.py)
[[ -n $FA_COMMIT && -n $NATTEN_SPEC ]] || { echo "[install] pins.py lacks FLUX_ACTION_COMMIT or NATTEN_SPEC" >&2; exit 2; }

export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$F3/uv_python
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)

echo "[install] 1/3 LeRobot environment -> $F3/venv"
UV_PROJECT_ENVIRONMENT=$F3/venv "${UV[@]}" sync --frozen --managed-python --python 3.12 \
    --project vla/flux3_action/env > "$F3/logs/install_venv.log" 2>&1 \
    || { tail -20 "$F3/logs/install_venv.log" >&2; exit 1; }

echo "[install] 2/3 flux-action $FA_COMMIT -> $F3/native"
NAT=$F3/native
if [[ "$(cat "$NAT/.commit" 2> /dev/null)" != "$FA_COMMIT" ]]; then
    SRC=$F3/native.git
    [[ -d $SRC ]] || git clone -q --bare https://github.com/black-forest-labs/flux-action.git "$SRC" || exit 1
    git -C "$SRC" cat-file -e "$FA_COMMIT^{commit}" 2> /dev/null || git -C "$SRC" fetch -q origin "$FA_COMMIT" || exit 1
    rm -rf "$NAT.part" && mkdir -p "$NAT.part" || exit 1
    git -C "$SRC" archive "$FA_COMMIT" | tar -x -C "$NAT.part" || exit 1
    [[ -d $NAT/.venv ]] && mv "$NAT/.venv" "$NAT.part/.venv"
    rm -rf "$NAT" && mv "$NAT.part" "$NAT" && echo "$FA_COMMIT" > "$NAT/.commit" || exit 1
fi
(cd "$NAT" && "${UV[@]}" sync --locked --managed-python --python 3.12 --extra encoders --extra data --extra serve \
    && "${UV[@]}" pip install --python .venv/bin/python "$NATTEN_SPEC" -f https://whl.natten.org/) \
    > "$F3/logs/install_native.log" 2>&1 || { tail -20 "$F3/logs/install_native.log" >&2; exit 1; }

echo "[install] 3/3 MuJoCo Menagerie (franka_emika_panda) -> $F3/menagerie"
MG_REC=$(git ls-tree HEAD third_party/mujoco_menagerie | awk '{print $3}')
[[ -n $MG_REC ]] || { echo "[install] third_party/mujoco_menagerie is not a submodule here" >&2; exit 2; }
git -C third_party/mujoco_menagerie rev-parse --git-dir > /dev/null 2>&1 \
    || git submodule update --init third_party/mujoco_menagerie || exit 1
git -C third_party/mujoco_menagerie cat-file -e "$MG_REC^{commit}" 2> /dev/null \
    || git -C third_party/mujoco_menagerie fetch -q origin "$MG_REC" || exit 1
MG=$F3/menagerie
if [[ "$(cat "$MG/.commit" 2> /dev/null)" != "$MG_REC" ]]; then
    rm -rf "$MG" && mkdir -p "$MG" || exit 1
    git -C third_party/mujoco_menagerie archive "$MG_REC" franka_emika_panda | tar -x -C "$MG" || exit 1
    echo "$MG_REC" > "$MG/.commit"
fi

# A record of what is installed: commits, lock files and the versions that the lesson depends on.
"$F3/venv/bin/python" -I - "$REPO/vla/flux3_action/env/uv.lock" "$NAT/uv.lock" "$NAT/.venv/bin/python" \
    "$FA_COMMIT" "$MG_REC" > "$F3/ENV_MANIFEST.json" <<'PY' || exit 1
import hashlib, json, subprocess, sys
from importlib.metadata import version
lock, native_lock, native_py, fa_commit, mg_commit = sys.argv[1:6]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
pkgs = ["torch", "torchvision", "transformers", "lerobot", "peft", "natten", "diffusers", "mujoco", "huggingface-hub"]
probe = "import json; from importlib.metadata import version as v; print(json.dumps({p: v(p) for p in %r}))" % (
    ["flux-action", "torch", "transformers", "natten"],)
native = json.loads(subprocess.run([native_py, "-I", "-c", probe], capture_output=True, text=True, check=True).stdout)
print(json.dumps({
    "python": sys.version.split()[0],
    "uv_lock_sha256": sha(lock),
    "lerobot_env": {p: version(p) for p in pkgs},
    "flux_action_commit": fa_commit,
    "native_uv_lock_sha256": sha(native_lock),
    "native_env": native,
    "menagerie_commit": mg_commit,
}, indent=1))
PY
"${UV[@]}" pip freeze --python "$F3/venv/bin/python" > "$F3/logs/freeze_venv.txt" 2> /dev/null
"${UV[@]}" pip freeze --python "$NAT/.venv/bin/python" > "$F3/logs/freeze_native.txt" 2> /dev/null
echo "[install] done: $F3/ENV_MANIFEST.json"
