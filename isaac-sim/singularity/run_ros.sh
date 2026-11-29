#!/usr/bin/env bash
# Run ROS 2 Jazzy commands (Nav2, MoveIt 2, slam_toolbox, YOLO, py_trees, Foxglove, RViz2)
# inside Singularity on Maxwell — drop-in replacement for docker/run_ros.sh.
#
# Singularity shares the compute node's network stack by default (like Docker --network host),
# so nodes here talk directly to Isaac Sim (run_isaac.sh) over FastDDS UDPv4.
#
# Examples (from repository root):
#   isaac-sim/singularity/run_ros.sh build                       # colcon build lime_ws into writable overlay
#   isaac-sim/singularity/run_ros.sh ros2 topic list
#   isaac-sim/singularity/run_ros.sh ros2 launch lime_isaac_bringup slam.launch.py rviz:=false
#   isaac-sim/singularity/run_ros.sh ros2 launch foxglove_bridge foxglove_bridge_launch.xml port:=8765
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LIME_SUBMODULE="$REPO_ROOT/third_party/turtlebot3-lime-isaac-sim"
SIF="${ROS_SIF:-/data/dust/user/oezkanay/containers/ros2_jazzy_lime.sif}"
ROS_OVERLAY="${ROS_OVERLAY:-/data/dust/user/oezkanay/ros2_ws/lime_isaac}"
ROS_HOME="${ROS_HOME:-/data/dust/user/oezkanay/.cache/lime_ros_home}"

[[ -f "$SIF" ]] || {
    echo "[run_ros] Missing Singularity image: $SIF" >&2
    echo "[run_ros] Build it first: sbatch --export=ALL,TARGET=ros slurms/isaac_build_sif.sh" >&2
    exit 2
}

mkdir -p "$ROS_OVERLAY" "$ROS_HOME"

ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-$(( $(id -u) % 100 + 1 ))}"
ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"

SING_ARGS=(
    exec --cleanenv
    --bind "$REPO_ROOT:/workspace:rw"
    --bind "$LIME_SUBMODULE:/lime:ro"
    --bind "$ROS_OVERLAY:/ros_overlay:rw"
    --bind "$ROS_HOME:/tmp/lime_home:rw"
    --bind "/data/dust/user/oezkanay:/data/dust/user/oezkanay:rw"
    --pwd /ros_overlay
    --env "HOME=/tmp/lime_home"
    --env "DISPLAY=${DISPLAY:-}"
    --env "QT_X11_NO_MITSHM=1"
    --env "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
    --env "ROS_AUTOMATIC_DISCOVERY_RANGE=$ROS_AUTOMATIC_DISCOVERY_RANGE"
    --env "RMW_IMPLEMENTATION=rmw_fastrtps_cpp"
    --env "FASTRTPS_DEFAULT_PROFILES_FILE=/lime/config/fastdds.xml"
    --env "FASTDDS_DEFAULT_PROFILES_FILE=/lime/config/fastdds.xml"
)

if [[ "${1:-}" == "build" ]]; then
    shift
    SELECT=""
    [[ $# -gt 0 ]] && SELECT="--packages-select $*"
    echo "[run_ros] Building TurtleBot3 Lime ROS 2 Jazzy packages into $ROS_OVERLAY (submodule stays clean)..."
    exec singularity "${SING_ARGS[@]}" "$SIF" bash -c \
        "source /opt/ros/jazzy/setup.bash && colcon build --base-paths /lime/ros2_ws/src --build-base /ros_overlay/build --install-base /ros_overlay/install --symlink-install $SELECT"
fi

if [[ $# -eq 0 ]]; then
    exec singularity "${SING_ARGS[@]}" "$SIF" bash -c \
        "source /opt/ros/jazzy/setup.bash && [ -f /ros_overlay/install/setup.bash ] && source /ros_overlay/install/setup.bash; exec bash"
fi

exec singularity "${SING_ARGS[@]}" "$SIF" bash -c \
    'source /opt/ros/jazzy/setup.bash; [ -f /ros_overlay/install/setup.bash ] && source /ros_overlay/install/setup.bash; exec "$@"' \
    -- "$@"
