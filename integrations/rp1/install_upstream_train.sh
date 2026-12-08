#!/bin/bash
# Install the upstream RoboParty training workspace without a container (ours).
# Run one time on a node with internet access, for example the login node. About 14 GB, 10 minutes.
#
#   bash integrations/rp1/install_upstream_train.sh
#
# Variables:
#   RP1_ROOT   target root. Default $IMV_DATA/rp1
#
# What it does:
#   1. Clones Isaac Lab v3.0.0 and Roboparty/roboparty_train (with robolab, rsl_rl and the two
#      description repositories as submodules) at fixed commits into $RP1_ROOT/train_ws.
#   2. Runs the locked `uv sync` of roboparty_train, without three packages.
#
# Why three packages stay out: omniverseclient 2.74.0, ovstage 0.2.1 and usd-optimize 1.3.1 ship
# only manylinux_2_35 wheels. Our nodes have glibc 2.34, so `uv sync --locked` stops there
# (log: ${IMV_LOGS:-logs}/rp1_isaaclab_native_probe.log). The MJWarp training path of
# RP1-Flat did not import them (Slurm job 26016936). The PhysX path (extra `physx`, Isaac Sim 6.2)
# needs glibc 2.35 and does not install here.
#
# This script copies no upstream file into our repository. Licenses: Isaac Lab BSD-3-Clause,
# robolab BSD-3-Clause, rsl_rl (fork) BSD-3-Clause, roboparty_train no license file,
# rp1_description no license file.

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
# shellcheck source=tools/env.sh
source "$REPO/tools/env.sh"
RP1_ROOT=${RP1_ROOT:-$IMV_DATA/rp1}
WS=$RP1_ROOT/train_ws
ISAACLAB_TAG=v3.0.0
ISAACLAB_SHA=e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
TRAIN_SHA=1d7fa2fbbd806d6fd38f808f647e5709a097808a

export UV_CACHE_DIR=$RP1_ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$RP1_ROOT/uv_python
mkdir -p "$WS"
cd "$WS"

if [[ ! -d IsaacLab-3.0.0/.git ]]; then
    git clone -q --depth 1 --branch "$ISAACLAB_TAG" --recursive https://github.com/isaac-sim/IsaacLab.git IsaacLab-3.0.0
fi
[[ $(git -C IsaacLab-3.0.0 rev-parse HEAD) == "$ISAACLAB_SHA" ]] || {
    echo "[rp1_install] IsaacLab-3.0.0 is not at $ISAACLAB_SHA" >&2; exit 2; }

if [[ ! -d roboparty_train/.git ]]; then
    git init -q roboparty_train
    git -C roboparty_train remote add origin https://github.com/Roboparty/roboparty_train.git
    git -C roboparty_train fetch -q --depth 1 origin "$TRAIN_SHA"
    git -C roboparty_train checkout -q FETCH_HEAD
fi
git -C roboparty_train submodule update -q --init --recursive --depth 1
echo "[rp1_install] roboparty_train $(git -C roboparty_train rev-parse --short HEAD)," \
     "robolab $(git -C roboparty_train/robolab rev-parse --short HEAD)," \
     "rsl_rl $(git -C roboparty_train/rsl_rl rev-parse --short HEAD)," \
     "rp1_description $(git -C roboparty_train/robolab/data/robots/roboparty/rp1 rev-parse --short HEAD)"

cd "$WS/roboparty_train"
pixi exec uv sync --locked --managed-python \
    --no-install-package omniverseclient \
    --no-install-package ovstage \
    --no-install-package usd-optimize

PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled .venv/bin/python - <<'PY'
import importlib.metadata as md
for name in ("torch", "isaaclab", "isaaclab-newton", "newton", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib", "robolab"):
    print(f"[rp1_install] {name} {md.version(name)}")
PY
PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled .venv/bin/isaaclab list_envs --keyword RP1 | grep -c 'RP1-' \
    | xargs -I{} echo "[rp1_install] RP1 tasks registered: {}"
echo "[rp1_install] done: $WS/roboparty_train/.venv ($(du -sh .venv | cut -f1))"
