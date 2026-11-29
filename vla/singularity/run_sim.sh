#!/usr/bin/env bash
# Run urdf2vla Isaac Lab Arena 3.0 / Isaac Sim 6.2 Python commands inside Singularity
# on a Maxwell RTX GPU node (L40S / RTX6000 / A6000). Replaces `docker exec urdf2vla-sim`.
#
# Examples (from repository root):
#   vla/singularity/run_sim.sh -m urdf2vla.sim.entry import_robot --project projects/franka
#   vla/singularity/run_sim.sh -m urdf2vla.sim.entry collect_dataset --project projects/franka --device scripted --num-demos 50
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
URDF2VLA_DIR="$REPO_ROOT/third_party/urdf2vla"
SIF="${VLA_ARENA_SIF:-/data/dust/user/oezkanay/containers/urdf2vla_arena.sif}"
CACHE_ROOT="${VLA_SIM_CACHE_ROOT:-/data/dust/user/oezkanay/.cache/urdf2vla_sim}"

[[ -f "$SIF" ]] || {
    echo "[vla/run_sim] Missing Singularity image: $SIF" >&2
    echo "[vla/run_sim] Build it first: sbatch --export=ALL,TARGET=arena slurms/vla_build_sif.sh" >&2
    exit 2
}

mkdir -p "$CACHE_ROOT/xdg_cache" "$CACHE_ROOT/xdg_data" "$CACHE_ROOT/omni_cache" \
         "$CACHE_ROOT/omni_data" "$CACHE_ROOT/nv" "$CACHE_ROOT/home"

# Always unset DISPLAY (leaving DISPLAY set stalls Isaac Sim Kit startup for minutes)
exec singularity exec --nv --cleanenv \
    --bind "$REPO_ROOT:/workspace:rw" \
    --bind "/data/dust/user/oezkanay:/data/dust/user/oezkanay:rw" \
    --bind "$CACHE_ROOT:/tmp/vla_sim_cache:rw" \
    --pwd "$REPO_ROOT" \
    --env "HOME=/tmp/vla_sim_cache/home" \
    --env "ACCEPT_EULA=Y" \
    --env "PRIVACY_CONSENT=Y" \
    --env "OMNI_KIT_ACCEPT_EULA=YES" \
    --env "HDF5_USE_FILE_LOCKING=FALSE" \
    --env "VLA_CACHE_ROOT=/tmp/vla_sim_cache" \
    --env "XDG_CACHE_HOME=/tmp/vla_sim_cache/xdg_cache" \
    --env "XDG_DATA_HOME=/tmp/vla_sim_cache/xdg_data" \
    --env "OMNI_CACHE_DIR=/tmp/vla_sim_cache/omni_cache" \
    --env "OMNI_USER_DATA_DIR=/tmp/vla_sim_cache/omni_data" \
    --env "PYTHONDONTWRITEBYTECODE=1" \
    --env "URDF2VLA_RUNTIME=$SCRIPT_DIR/runtime_maxwell.yaml" \
    --env "PYTHONPATH=$URDF2VLA_DIR/src:$REPO_ROOT:$REPO_ROOT/vla" \
    "$SIF" /workspaces/isaaclab_arena/submodules/IsaacLab/isaaclab.sh -p "$@"
