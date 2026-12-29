#!/bin/bash
# Start one ros2srrc robot headless, run the motion check and one upstream program, stop all (ours).
#
#   bash integrations/ros2srrc/run_check.sh mock      # ros2_control mock hardware, no simulator
#   bash integrations/ros2srrc/run_check.sh gz        # Gz Harmonic, server only
#
# Variables:
#   PACKAGE      robot package. Default ros2srrc_irb120
#   CONFIG       configuration ID. Default irb120_1
#   PROGRAM      upstream program of ros2srrc_execution/programs. Default: ROBOT_demo. "none" = no program
#   OUT          output directory. Default $IMV_LOGS/ros2srrc/MODE_JOB (IMV_LOGS default: logs/ of the repository)
#   RENDERING    true: start the Gz server with --headless-rendering. Default false
#   CHECK_ARGS   more arguments for check_motion.py, for example "--speed 1.0"
#   ROS2SRRC_WS, RMW_IMPLEMENTATION, ROS_DOMAIN_ID: see env.sh
#
# Outputs in OUT: launch.log, check_report.json, program.log, program_report.json
# Exit status: 0 = both checks print PASS. 1 = a check failed. 2 = setup error.

set -uo pipefail
MODE=${1:-mock}
[[ $MODE == mock || $MODE == gz ]] || { echo "[srrc_run] usage: run_check.sh mock|gz" >&2; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
source "$HERE/env.sh" || exit 2
[[ -f $ROS2SRRC_WS/install/setup.bash ]] || { echo "[srrc_run] no build. Run: bash integrations/ros2srrc/build_ws.sh" >&2; exit 2; }

PACKAGE=${PACKAGE:-ros2srrc_irb120}
CONFIG=${CONFIG:-irb120_1}
RENDERING=${RENDERING:-false}
OUT=${OUT:-${IMV_LOGS:-$REPO/logs}/ros2srrc/${MODE}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}
mkdir -p "$OUT"
ROBOT=$(python -c 'import sys
sys.path.insert(0, sys.argv[1])
import srrc_lib
from ament_index_python.packages import get_package_share_directory
print(srrc_lib.load_configuration(get_package_share_directory(sys.argv[2]), sys.argv[3])["rob"])' \
    "$HERE" "$PACKAGE" "$CONFIG") || { echo "[srrc_run] cannot read the configuration $PACKAGE $CONFIG" >&2; exit 2; }
PROGRAM=${PROGRAM:-${ROBOT}_demo}
SIM_TIME=(); [[ $MODE == gz ]] && SIM_TIME=(--sim-time)

echo "[srrc_run] mode $MODE, $PACKAGE $CONFIG (robot $ROBOT), host $(hostname), job ${SLURM_JOB_ID:-local}"
echo "[srrc_run] RMW $RMW_IMPLEMENTATION, ROS_DOMAIN_ID $ROS_DOMAIN_ID, GZ_PARTITION $GZ_PARTITION, DISPLAY '${DISPLAY:-}'"
echo "[srrc_run] output $OUT"

# A new session: one signal to the process group stops the launch and all its nodes.
setsid ros2 launch "$HERE/launch/headless.launch.py" package:="$PACKAGE" config:="$CONFIG" \
    hardware:="$MODE" rendering:="$RENDERING" > "$OUT/launch.log" 2>&1 &
LAUNCH=$!
stop_launch() {
    kill -INT -- "-$LAUNCH" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$LAUNCH" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- "-$LAUNCH" 2>/dev/null
    wait "$LAUNCH" 2>/dev/null
}
trap stop_launch EXIT

# shellcheck disable=SC2086
python "$HERE/check_motion.py" --package "$PACKAGE" --config "$CONFIG" --label "$MODE" "${SIM_TIME[@]}" \
    --report "$OUT/check_report.json" ${CHECK_ARGS:-}
CHECK=$?

PROG=0
if [[ $PROGRAM != none && $CHECK != 2 ]]; then
    python "$HERE/run_program.py" --program "$PROGRAM" --robot "$ROBOT" --label "$MODE" \
        --log "$OUT/program.log" --report "$OUT/program_report.json"
    PROG=$?
fi

echo "[srrc_run] nodes: $(ros2 node list --no-daemon --spin-time 3 2>/dev/null | sort -u | tr '\n' ' ')"
# Count the error lines of the run. Lines after this point belong to the shutdown.
lines=$(wc -l < "$OUT/launch.log")
errors=$(head -n "$lines" "$OUT/launch.log" | grep -E '\[ERROR\]|\[FATAL\]|process has died' \
         | grep -c -v 'No 3D sensor plugin' || true)
stop_launch
trap - EXIT
echo "[srrc_run] launch log before the stop: $errors lines with ERROR, FATAL or 'process has died'," \
     "the octomap notice of move_group not counted ($OUT/launch.log)"
if [[ $CHECK == 0 && $PROG == 0 ]]; then
    echo "[srrc_run] $MODE: PASS"
    exit 0
fi
echo "[srrc_run] $MODE: FAIL (check_motion $CHECK, run_program $PROG)"
exit 1
