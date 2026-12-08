# Source this file (bash). It activates the ros2srrc pixi environment and, if it exists, the colcon workspace.
#
#   source integrations/ros2srrc/env.sh
#
# Variables (set them before you source the file):
#   ROS2SRRC_WS          work directory. Default $IMV_DATA/ros2srrc_ws
#   RMW_IMPLEMENTATION   default rmw_cyclonedds_cpp, the value that upstream sets
#                        (third_party/ros2srrc/instructions/Installation.md:71-73)
#   ROS_DOMAIN_ID        default: 1 + (user id modulo 100)
#   ROS2SRRC_NO_OVERLAY  1: do not source $ROS2SRRC_WS/install/setup.bash (build_ws.sh sets it)
#
# The file needs no network: `pixi shell-hook --frozen` reads the installed environment only.
# ROS setup files read unset variables. Thus this file switches `set -u` off while it sources them.

# tools/env.sh loads your site file and sets IMV_DATA.
# Put a recent pixi on PATH, for example in the site file: pixi 0.63 cannot read lock file version 7.
_srrc_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=tools/env.sh
source "$_srrc_repo/tools/env.sh"
ROS2SRRC_WS=${ROS2SRRC_WS:-$IMV_DATA/ros2srrc_ws}
export ROS2SRRC_WS
if [[ ! -d $ROS2SRRC_WS/env/.pixi/envs/default ]]; then
    echo "[ros2srrc_env] no environment in $ROS2SRRC_WS/env. Run: bash integrations/ros2srrc/install_env.sh" >&2
    return 2 2>/dev/null || exit 2
fi

_srrc_nounset=0
case $- in *u*) _srrc_nounset=1; set +u ;; esac

_srrc_hook=$(pixi shell-hook --frozen --manifest-path "$ROS2SRRC_WS/env/pixi.toml") || {
    echo "[ros2srrc_env] pixi shell-hook failed ($(command -v pixi), $(pixi --version 2>&1))" >&2
    return 2 2>/dev/null || exit 2
}
eval "$_srrc_hook"
unset _srrc_hook
if [[ ${ROS2SRRC_NO_OVERLAY:-0} != 1 && -f $ROS2SRRC_WS/install/setup.bash ]]; then
    source "$ROS2SRRC_WS/install/setup.bash"
fi

# Keep the ROS 2 and Gz traffic on this machine. A cluster node has other users.
export RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-$(( $(id -u) % 100 + 1 ))}
export GZ_IP=127.0.0.1
export GZ_PARTITION=${GZ_PARTITION:-ros2srrc_$(id -un)_${SLURM_JOB_ID:-local}}
export ROS_LOG_DIR=${ROS_LOG_DIR:-${IMV_LOGS:-$_srrc_repo/logs}/ros}
export PYTHONDONTWRITEBYTECODE=1          # keep third_party/ros2srrc and integrations/ free of __pycache__
mkdir -p "$ROS_LOG_DIR"

if [[ $_srrc_nounset == 1 ]]; then set -u; fi
unset _srrc_nounset _srrc_repo
