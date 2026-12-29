#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# GPU: RT cores for rendering (L40S, RTX 6000, A6000)
#SBATCH --job-name=isaac_lime_sim
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Run a tutorial of isaac-sim/tutorials/ or of third_party/turtlebot3-lime-isaac-sim/isaac/ as a job.
# BACKEND=isaac needs isaac_sim_62.sif and a GPU with RT cores. Submit from the repository root.
#
# Examples:
#   # Tutorial 02 on the NumPy twin, without a container:
#   sbatch --export=ALL,TUTORIAL=isaac-sim/tutorials/02_sensor_fusion_ekf.py,BACKEND=twin slurms/isaac_lime_sim.sh
#
#   # Tutorial 06 in Isaac Sim 6.2:
#   sbatch --export=ALL,TUTORIAL=isaac-sim/tutorials/06_full_autonomy_fusion_rl.py,BACKEND=isaac slurms/isaac_lime_sim.sh
#
#   # Upstream tutorial 14 (SLAM) with the ROS 2 container on the same node:
#   sbatch --export=ALL,TUTORIAL=third_party/turtlebot3-lime-isaac-sim/isaac/14_slam.py,BACKEND=isaac,WITH_ROS=1,ROS_CMD="ros2 launch lime_isaac_bringup slam.launch.py rviz:=false" slurms/isaac_lime_sim.sh
#
# Variables:
#   TUTORIAL    script path from the repository root (default: isaac-sim/tutorials/06_full_autonomy_fusion_rl.py)
#   BACKEND     isaac (default: Isaac Sim 6.2 in Singularity) or twin (NumPy model on the CPU, pixi environment)
#   WITH_ROS    1 starts ROS_CMD in ros2_jazzy_lime.sif on the same node (default: 0)
#   ROS_CMD     the ROS 2 command for WITH_ROS=1
#   LIVESTREAM  none (default) or webrtc (TCP port 49100 and UDP port 47998 of the node)
#   OUT_ROOT    output folder for figures, .npz and .rrd files (default: $HOME/isaac_lime_runs)
#   EXTRA_ARGS  more flags for the tutorial (default: --test)

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
[[ -f pixi.toml && -d isaac-sim ]] || {
    echo "[isaac_lime_sim] $PWD is not this repository. Submit from the repository root." >&2
    exit 2
}

TUTORIAL=${TUTORIAL:-isaac-sim/tutorials/06_full_autonomy_fusion_rl.py}
BACKEND=${BACKEND:-isaac}
WITH_ROS=${WITH_ROS:-0}
ROS_CMD=${ROS_CMD:-"ros2 launch lime_isaac_bringup view_robot.launch.py"}
LIVESTREAM=${LIVESTREAM:-none}
OUT_ROOT=${OUT_ROOT:-$HOME/isaac_lime_runs}
RUN_DIR="$OUT_ROOT/${SLURM_JOB_NAME:-isaac_lime_sim}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"
EXTRA_ARGS=${EXTRA_ARGS:---test}
read -r -a EXTRA <<< "$EXTRA_ARGS"

[[ -f "$TUTORIAL" ]] || { echo "[isaac_lime_sim] Tutorial script not found: $TUTORIAL" >&2; exit 2; }
mkdir -p "$RUN_DIR"

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-$(( $(id -u) % 100 + 1 ))}
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

echo "[isaac_lime_sim] node=$(hostname -f) gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)"
echo "[isaac_lime_sim] tutorial=$TUTORIAL backend=$BACKEND with_ros=$WITH_ROS livestream=$LIVESTREAM out=$RUN_DIR"

if [[ "$LIVESTREAM" == "webrtc" ]]; then
    echo "[isaac_lime_sim] stream: connect the Isaac Sim WebRTC client to $(hostname -f) (TCP 49100, UDP 47998)"
fi

ROS_PID=""
cleanup() {
    if [[ -n "$ROS_PID" ]]; then
        kill -TERM "$ROS_PID" 2>/dev/null || true
        sleep 2
        kill -KILL "$ROS_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if [[ "$WITH_ROS" == "1" ]]; then
    echo "[isaac_lime_sim] starting ROS 2 Jazzy Singularity stack: $ROS_CMD"
    isaac-sim/singularity/run_ros.sh bash -c "$ROS_CMD" > "$RUN_DIR/ros.log" 2>&1 &
    ROS_PID=$!
    sleep 4
fi

set -u

LOG_FILE="$RUN_DIR/sim.log"
if [[ "$BACKEND" == "isaac" ]]; then
    if [[ "$TUTORIAL" == isaac-sim/* ]]; then
        isaac-sim/singularity/run_isaac.sh "$TUTORIAL" \
            --backend isaac --headless --livestream "$LIVESTREAM" --out "$RUN_DIR" "${EXTRA[@]}" \
            2>&1 | tee "$LOG_FILE"
        STATUS=${PIPESTATUS[0]}
    else
        # Upstream third_party/turtlebot3-lime-isaac-sim/isaac/ script
        isaac-sim/singularity/run_isaac.sh "$TUTORIAL" --headless "${EXTRA[@]}" 2>&1 | tee "$LOG_FILE"
        STATUS=${PIPESTATUS[0]}
    fi
else
    set +u
    HOOK=$(pixi shell-hook --frozen --no-install) || { echo "[isaac_lime_sim] pixi shell-hook failed" >&2; exit 2; }
    eval "$HOOK"
    set -u
    python "$TUTORIAL" --backend twin --headless --out "$RUN_DIR" "${EXTRA[@]}" 2>&1 | tee "$LOG_FILE"
    STATUS=${PIPESTATUS[0]}
fi

# Convert the recorded .npz episodes to Rerun .rrd files
PG_PY="$PWD/third_party/mujoco_playground/.venv/bin/python"
if [[ -x "$PG_PY" ]] && find "$RUN_DIR" -name '*.npz' -print -quit | grep -q .; then
    "$PG_PY" isaac-sim/tools/export_rerun.py "$RUN_DIR" || true
fi

echo "[isaac_lime_sim] outputs in $RUN_DIR:"
ls -lh "$RUN_DIR" | head -20
echo "[isaac_lime_sim] to view the .rrd recordings:"
echo "  sbatch --export=ALL,MODE=rerun,RUN_DIR=$RUN_DIR slurms/isaac_lime_view.sh"
exit "$STATUS"
