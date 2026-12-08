#!/bin/bash
# Smoke test of the ROS 2 lab. Run from the repository root:
#   pixi run -e ros ros-smoke
# It starts the simulated arm, records a bag, moves the arm and checks the result.
set -u
cd "$(dirname "$0")/../.."
# shellcheck source=tools/env.sh
source tools/env.sh   # your site file can set IMV_LOGS

# Keep the ROS traffic on this machine. A login node has other users.
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID=$(( $(id -u) % 100 + 1 ))
export ROS_LOG_DIR=${ROS_LOG_DIR:-${IMV_LOGS:-logs}/ros}
BAG=${BAG:-${IMV_LOGS:-logs}/ros/so101_smoke_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$ROS_LOG_DIR"

python integrations/ros2/so101_sim_node.py &
SIM=$!
ros2 bag record --storage mcap --output "$BAG" --topics /joint_states /so101/joint_command &
REC=$!
sleep 5

python integrations/ros2/so101_commander.py
MOVE=$?

echo "--- topics"
ros2 topic list --no-daemon --spin-time 5
# Stop the recorder first: it closes the bag file on SIGTERM.
# A background job of a script ignores SIGINT, thus SIGTERM.
kill -TERM $REC; sleep 3; kill -KILL $REC 2>/dev/null
kill -TERM $SIM; sleep 1; kill -KILL $SIM 2>/dev/null
wait 2>/dev/null
echo "--- bag"
ros2 bag info "$BAG"

if [ $MOVE -eq 0 ]; then echo "SMOKE TEST PASSED"; else echo "SMOKE TEST FAILED"; fi
exit $MOVE
