# Source this file (bash). It activates the Stereo_VO pixi environment and, if it exists, the colcon workspace.
#
#   source integrations/stereo_vo/env.sh
#
# Variables (set them before you source the file):
#   STEREO_VO_WS          work directory. Default $IMV_DATA/stereo_vo
#   STEREO_VO_NO_OVERLAY  1: do not source $STEREO_VO_WS/ws/install/setup.bash (build.sh sets it)
#   ROS_DOMAIN_ID         default: 1 + (user id modulo 100)
#
# The file needs no network: `pixi shell-hook --frozen` reads the installed environment only.
# ROS setup files read unset variables. Thus this file switches `set -u` off while it sources them.

_svo_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=tools/env.sh
source "$_svo_repo/tools/env.sh"
STEREO_VO_WS=${STEREO_VO_WS:-$IMV_DATA/stereo_vo}
export STEREO_VO_WS
if [[ ! -d $STEREO_VO_WS/env/.pixi/envs/default ]]; then
    echo "[stereo_vo_env] no environment in $STEREO_VO_WS/env. Run: bash integrations/stereo_vo/install_env.sh" >&2
    return 2 2>/dev/null || exit 2
fi

_svo_nounset=0
case $- in *u*) _svo_nounset=1; set +u ;; esac

_svo_hook=$(pixi shell-hook --frozen --manifest-path "$STEREO_VO_WS/env/pixi.toml") || {
    echo "[stereo_vo_env] pixi shell-hook failed ($(command -v pixi), $(pixi --version 2>&1))" >&2
    return 2 2>/dev/null || exit 2
}
eval "$_svo_hook"
unset _svo_hook
if [[ ${STEREO_VO_NO_OVERLAY:-0} != 1 && -f $STEREO_VO_WS/ws/install/setup.bash ]]; then
    source "$STEREO_VO_WS/ws/install/setup.bash"
fi

# Keep the ROS 2 traffic on this machine: a cluster node has other users.
export RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-$(( $(id -u) % 100 + 1 ))}
export ROS_LOG_DIR=${ROS_LOG_DIR:-${IMV_LOGS:-$_svo_repo/logs}/ros}
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p "$ROS_LOG_DIR"

if [[ $_svo_nounset == 1 ]]; then set -u; fi
unset _svo_nounset _svo_repo
