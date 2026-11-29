#!/usr/bin/env bash
# Run Isaac Sim 6.2 Python scripts inside Singularity on a Maxwell RTX GPU node.
#
# Replaces third_party/turtlebot3-lime-isaac-sim/scripts/isaac_env.sh on clusters
# with EL9 (glibc 2.34) and Singularity instead of Ubuntu 24.04 + Docker.
#
# Examples (from repository root, on an L40S / RTX6000 / A6000 compute node):
#   isaac-sim/singularity/run_isaac.sh isaac-sim/tutorials/01_lime_physics_and_control.py --backend isaac --headless --test
#   isaac-sim/singularity/run_isaac.sh third_party/turtlebot3-lime-isaac-sim/isaac/00_check_setup.py --headless --test
#   isaac-sim/singularity/run_isaac.sh isaac-sim/tutorials/06_full_autonomy_fusion_rl.py --backend isaac --headless --livestream webrtc
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LIME_SUBMODULE="$REPO_ROOT/third_party/turtlebot3-lime-isaac-sim"
SIF="${ISAAC_SIF:-/data/dust/user/oezkanay/containers/isaac_sim_62.sif}"
CACHE_ROOT="${ISAAC_CACHE_ROOT:-/data/dust/user/oezkanay/.cache/isaac_sim}"

[[ -f "$SIF" ]] || {
    echo "[run_isaac] Missing Singularity image: $SIF" >&2
    echo "[run_isaac] Build it first: sbatch --export=ALL,TARGET=isaac slurms/isaac_build_sif.sh" >&2
    exit 2
}

mkdir -p "$CACHE_ROOT/xdg_cache" "$CACHE_ROOT/xdg_data" "$CACHE_ROOT/omni_cache" \
         "$CACHE_ROOT/omni_data" "$CACHE_ROOT/warp" "$CACHE_ROOT/home"

# Isolate DDS traffic to this user & node (matches integrations/ros2/smoke_test.sh)
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-$(( $(id -u) % 100 + 1 ))}"
ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"

# Clean host ROS vars so Isaac Sim loads ONLY its bundled ROS 2 Jazzy libraries
exec singularity exec --nv --cleanenv \
    --bind "$REPO_ROOT:/workspace:rw" \
    --bind "$LIME_SUBMODULE:/lime:rw" \
    --bind "$CACHE_ROOT:/tmp/isaac_cache:rw" \
    --bind "/data/dust/user/oezkanay:/data/dust/user/oezkanay:rw" \
    --pwd /workspace \
    --env "HOME=/tmp/isaac_cache/home" \
    --env "OMNI_KIT_ACCEPT_EULA=YES" \
    --env "ISAAC_CACHE_ROOT=/tmp/isaac_cache" \
    --env "XDG_CACHE_HOME=/tmp/isaac_cache/xdg_cache" \
    --env "XDG_DATA_HOME=/tmp/isaac_cache/xdg_data" \
    --env "OMNI_CACHE_DIR=/tmp/isaac_cache/omni_cache" \
    --env "OMNI_USER_DATA_DIR=/tmp/isaac_cache/omni_data" \
    --env "WARP_CACHE_PATH=/tmp/isaac_cache/warp" \
    --env "ROS_DISTRO=jazzy" \
    --env "ROS_DOMAIN_ID=$ROS_DOMAIN_ID" \
    --env "ROS_AUTOMATIC_DISCOVERY_RANGE=$ROS_AUTOMATIC_DISCOVERY_RANGE" \
    --env "RMW_IMPLEMENTATION=rmw_fastrtps_cpp" \
    --env "FASTRTPS_DEFAULT_PROFILES_FILE=/lime/config/fastdds.xml" \
    --env "FASTDDS_DEFAULT_PROFILES_FILE=/lime/config/fastdds.xml" \
    --env "PYTHONPATH=/workspace:/workspace/isaac-sim:/lime/isaac" \
    "$SIF" /opt/isaac_venv/bin/python "$@"
