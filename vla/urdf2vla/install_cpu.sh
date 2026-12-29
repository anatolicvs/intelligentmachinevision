#!/usr/bin/env bash
# Level 1 (CPU) of the urdf2vla lesson: upstream urdf2vla at the pinned commit, its Python environment, and the robots
# of its examples. No GPU, no Docker, no root.
#
#   bash vla/urdf2vla/install_cpu.sh
#
# What it makes, under $IMV_DATA/urdf2vla (or URDF2VLA_DATA):
#   upstream_<commit>/   a git worktree of third_party/urdf2vla at UPSTREAM_COMMIT (the submodule itself does not move)
#   venv/                uv venv, Python 3.12, upstream urdf2vla[view,dev] + xacro + h5py (merge_demos.py) (editable install of the worktree)
#   upstream_<commit>/examples/crx3ia/fanuc_description   FANUC CRX-3iA URDF (examples/crx3ia/fetch_urdf.sh, PyPI xacro)
#   upstream_<commit>/external/openarm_description         Enactic OpenArm v2.0 URDF (git clone at OPENARM_COMMIT)
#   upstream_<commit>/examples/franka/.../dual_panda.urdf  the synthetic two-arm Franka (examples/dual_franka)
set -euo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
D=${URDF2VLA_DATA:-$IMV_DATA/urdf2vla}
UPSTREAM_COMMIT=${UPSTREAM_COMMIT:-78a6c1e}          # vla/urdf2vla/pins.py UPSTREAM_COMMIT
OPENARM_COMMIT=${OPENARM_COMMIT:-$(sed -n 's/^OPENARM_COMMIT = "\(.*\)".*/\1/p' "$REPO/vla/urdf2vla/pins.py")}
WT=$D/upstream_$UPSTREAM_COMMIT
VENV=$D/venv
tag="[urdf2vla_cpu]"
export UV_CACHE_DIR=$D/uv_cache UV_PYTHON_INSTALL_DIR=$D/uv_python UV_LINK_MODE=copy
uv() { pixi exec uv "$@"; }
mkdir -p "$D/logs"

SUB=$REPO/third_party/urdf2vla
if [[ ! -d $WT ]]; then
    git -C "$SUB" cat-file -e "$UPSTREAM_COMMIT^{commit}" 2>/dev/null || git -C "$SUB" fetch --quiet origin
    git -C "$SUB" worktree add --detach "$WT" "$UPSTREAM_COMMIT"
fi
echo "$tag upstream $(git -C "$WT" log --oneline -1)"

[[ -x $VENV/bin/python ]] || uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" -e "$WT[view,dev]" xacro h5py
echo "$tag venv $("$VENV/bin/python" --version)"

# FANUC CRX-3iA: the upstream script clones fanuc_description at a fixed commit and runs xacro (no ROS needed)
[[ -f $WT/examples/crx3ia/fanuc_description/crx3ia.urdf ]] || PATH=$VENV/bin:$PATH bash "$WT/examples/crx3ia/fetch_urdf.sh"
# OpenArm v2.0: upstream tests look for it in external/openarm_description
if [[ ! -d $WT/external/openarm_description/.git ]]; then
    git clone --quiet --filter=blob:none https://github.com/enactic/openarm_description "$WT/external/openarm_description"
fi
git -C "$WT/external/openarm_description" checkout --quiet "$OPENARM_COMMIT"
# Two Franka arms on one base (synthetic, no download)
"$VENV/bin/python" "$WT/examples/dual_franka/make_dual_panda.py"
echo "$tag robots ready"
