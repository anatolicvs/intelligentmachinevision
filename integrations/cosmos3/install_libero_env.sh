#!/bin/bash
# Create the Python 3.10 environment of the LIBERO simulator client (ours). No Docker, no sudo.
# Run one time on a node with internet access, for example the login node.
#
#   bash integrations/cosmos3/install_libero_env.sh
#
# Why a second environment: the simulator needs robosuite 1.4.1 and mujoco 2.3.7. The framework environment has
# mujoco 3.10.0 (third_party/cosmos-framework/docs/action_policy_libero_posttrain.md:105-106, pyproject.toml:124).
# The package list is the list of docs/action_policy_libero_posttrain.md:116-119, with five changes:
#   1. LIBERO is a clone at one commit in $COSMOS_ROOT/LIBERO. The commit is the commit of the copy that
#      vla/libero_eval uses (third_party/openpi/third_party/libero), so the two lessons use the same simulator code.
#   2. LIBERO is not installed (`-e`). PYTHONPATH points to the clone at run time.
#   3. One install command resolves all packages together, so robosuite is 1.4.1 from the start.
#   4. torch is the CPU build 2.5.1: the client uses torch only to read the start states.
#   5. egl-probe is left out: it does not build here and the client does not import it (see below).
# The LIBERO configuration file is written by slurms/cosmos3_libero_eval.sh, not into the home directory.
#
# Result:
#   $COSMOS_ROOT/libero_venv   Python 3.10: robosuite 1.4.1, mujoco 2.3.7, numpy 1.22.4, torch 2.5.1+cpu
#   $COSMOS_ROOT/LIBERO        LIBERO sources (MIT), commit f78abd6

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# env.sh sources tools/env.sh first: the site settings, pixi and IMV_DATA.
# shellcheck source=integrations/cosmos3/env.sh
source "$HERE/env.sh"
LIBERO_SHA=f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
LIBERO_DIR=$COSMOS_ROOT/LIBERO
VENV=$COSMOS_ROOT/libero_venv

if [[ ! -d $LIBERO_DIR/.git ]]; then
    git init -q "$LIBERO_DIR"
    git -C "$LIBERO_DIR" remote add origin https://github.com/Lifelong-Robot-Learning/LIBERO.git
    git -C "$LIBERO_DIR" fetch -q --depth 1 origin "$LIBERO_SHA"
    git -C "$LIBERO_DIR" checkout -q FETCH_HEAD
fi
echo "[cosmos3_libero_env] LIBERO at $(git -C "$LIBERO_DIR" rev-parse HEAD)"

if [[ ! -x $VENV/bin/python ]]; then
    cosmos_uv venv --python 3.10 "$VENV"   # env.sh sets UV_PYTHON_PREFERENCE=only-managed
fi
# egl-probe 1.0.2 is a dependency of robomimic 0.2.0 and has no wheel. Its build fails on our cluster
# ("-- Configuring incomplete, errors occurred!", then "Command 'cmake ..; make -j' returned non-zero exit status 2").
# The client does not import it, and the environment of vla/libero_eval has none. The override removes it.
OVERRIDES=$(mktemp)
echo "egl-probe ; sys_platform == 'never'" > "$OVERRIDES"
cosmos_uv pip install --python "$VENV/bin/python" \
    -r "$LIBERO_DIR/requirements.txt" \
    "robosuite==1.4.1" "mujoco==2.3.7" "torch==2.5.1+cpu" loguru requests scipy pillow numpy \
    --override "$OVERRIDES" \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
rm -f "$OVERRIDES"

# robosuite prints a warning at each import until this file exists (docs/action_policy_libero_posttrain.md:121).
ROBOSUITE=$(PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -c "import importlib.util, os; print(os.path.dirname(importlib.util.find_spec('robosuite').origin))")
[[ -f $ROBOSUITE/macros_private.py ]] || PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" "$ROBOSUITE/scripts/setup_macros.py"

PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" - <<'PY'
import importlib.metadata as md
import platform
print(f"[cosmos3_libero_env] python {platform.python_version()}")
for name in ("robosuite", "mujoco", "numpy", "torch", "bddl", "robomimic", "gym", "scipy", "pillow", "requests"):
    print(f"[cosmos3_libero_env] {name} {md.version(name)}")
PY
du -sh "$VENV" "$LIBERO_DIR" | sed 's/^/[cosmos3_libero_env] /'
echo "[cosmos3_libero_env] done: $VENV"
