#!/usr/bin/env bash
# Run a ROS 2 node, launch file, experiment or test of integrations/policy_api/ros2 under pixi -e ros.
#
#   bash integrations/policy_api/ros2/run.sh launch source:=synthetic duration:=5.0
#   bash integrations/policy_api/ros2/run.sh experiments all
#   bash integrations/policy_api/ros2/run.sh pytest
#   bash integrations/policy_api/ros2/run.sh camera_node --ros-args -p source:=synthetic -p duration:=3.0
#
# Sets ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST and an isolated ROS_DOMAIN_ID so tests never collide on shared hosts.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
# shellcheck source=/dev/null
source "$repo/tools/env.sh"
root=${POLICY_API_ROOT:-$IMV_DATA/policy_api}

export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-$(( ( $(id -u) * 13 + $$ ) % 100 + 1 ))}
export ROS_LOG_DIR=${ROS_LOG_DIR:-${IMV_LOGS:-$repo/logs}/ros}
mkdir -p "$ROS_LOG_DIR"

if [[ -z ${IMV_NODE_ALIAS:-} ]]; then
  IMV_NODE_ALIAS=$(pixi run --frozen -e pora python "$repo/tools/public_export.py" pseudonym "$(hostname -s)" \
                   2>/dev/null | awk 'END {print $NF}') || true
fi

cmd=${1:-launch}
shift || true
cd "$repo"

COMMON_ENV=(
  PYTHONNOUSERSITE=1
  PYTHONPATH="$repo"
  POLICY_API_ROOT="$root"
  IMV_NODE_ALIAS="${IMV_NODE_ALIAS:-not recorded}"
  ROS_AUTOMATIC_DISCOVERY_RANGE="$ROS_AUTOMATIC_DISCOVERY_RANGE"
  ROS_DOMAIN_ID="$ROS_DOMAIN_ID"
  ROS_LOG_DIR="$ROS_LOG_DIR"
  HF_HUB_OFFLINE=1
  TRANSFORMERS_OFFLINE=1
  USE_HUB_KERNELS=0
  MPLBACKEND=Agg
)
if [[ -d "$root/edge_venv/lib/python3.12/site-packages" ]]; then
  COMMON_ENV+=(EDGE_SITE_PACKAGES="$root/edge_venv/lib/python3.12/site-packages")
fi

case "$cmd" in
  launch)
    exec env "${COMMON_ENV[@]}" pixi run --frozen -e ros ros2 launch \
      "$here/launch/pipeline.launch.py" "$@"
    ;;
  pytest)
    exec env "${COMMON_ENV[@]}" pixi run --frozen -e ros python -m pytest \
      "$here/tests" -v -p no:cacheprovider "$@"
    ;;
  *)
    exec env "${COMMON_ENV[@]}" pixi run --frozen -e ros python -m "integrations.policy_api.ros2.$cmd" "$@"
    ;;
esac
