#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --partition=allgpu
#SBATCH --constraint="L40S|RTX6000|A6000"
#SBATCH --job-name=isaac_lime_sim
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Run any TurtleBot3 Lime tutorial (transferred isaac-sim/tutorials/*.py OR
# upstream third_party/turtlebot3-lime-isaac-sim/isaac/*.py) on a Maxwell RTX
# GPU node (L40S / RTX6000 / A6000) using Singularity instead of Docker.
# Submit from the repository root.
#
# Examples:
#   # Run transferred Tutorial 02 (Bias-Aware EKF) on CPU/GPU twin (no SIF needed):
#   sbatch --export=ALL,TUTORIAL=isaac-sim/tutorials/02_sensor_fusion_ekf.py,BACKEND=twin slurms/isaac_lime_sim.sh
#
#   # Run transferred Tutorial 06 inside Isaac Sim 6.2 Singularity on RTX GPU:
#   sbatch --export=ALL,TUTORIAL=isaac-sim/tutorials/06_full_autonomy_fusion_rl.py,BACKEND=isaac slurms/isaac_lime_sim.sh
#
#   # Run upstream Tutorial 14 (SLAM) with ROS 2 Jazzy Singularity co-launched:
#   sbatch --export=ALL,TUTORIAL=third_party/turtlebot3-lime-isaac-sim/isaac/14_slam.py,BACKEND=isaac,WITH_ROS=1,ROS_CMD="ros2 launch lime_isaac_bringup slam.launch.py rviz:=false" slurms/isaac_lime_sim.sh
#
# Variables:
#   TUTORIAL    Script path relative to repo root (default: isaac-sim/tutorials/06_full_autonomy_fusion_rl.py)
#   BACKEND     twin (pixi, fast CPU/GPU) or isaac (Singularity Isaac Sim 6.2, default: isaac)
#   WITH_ROS    1 to co-launch ROS 2 Jazzy Singularity on the same compute node (default: 0)
#   ROS_CMD     Command to run inside ros2_jazzy_lime.sif when WITH_ROS=1
#   LIVESTREAM  none (default) or webrtc (for macOS Isaac Sim WebRTC Streaming Client)
#   OUT_ROOT    Output folder for figures, .npz, and .rrd (default: /data/dust/user/oezkanay/isaac_lime_runs)
#   EXTRA_ARGS  Extra flags forwarded to the tutorial script (default: --test)

set +u

cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}" || exit 1
[[ -f pixi.toml && -d isaac-sim ]] || {
    echo "[isaac_lime_sim] $PWD is not the repository root. Submit from the root." >&2
    exit 2
}

TUTORIAL=${TUTORIAL:-isaac-sim/tutorials/06_full_autonomy_fusion_rl.py}
BACKEND=${BACKEND:-isaac}
WITH_ROS=${WITH_ROS:-0}
ROS_CMD=${ROS_CMD:-"ros2 launch lime_isaac_bringup view_robot.launch.py"}
LIVESTREAM=${LIVESTREAM:-none}
OUT_ROOT=${OUT_ROOT:-/data/dust/user/oezkanay/isaac_lime_runs}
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
    echo "[isaac_lime_sim] macOS tunnel: ./isaac-sim/tools/macos_tunnel.sh $(hostname -f) webrtc"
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
    [[ -f /etc/profile.d/modules.sh ]] && source /etc/profile.d/modules.sh
    command -v module >/dev/null 2>&1 && { module load maxwell pixi 2>/dev/null || true; }
    HOOK=$(pixi shell-hook --frozen --no-install) || { echo "[isaac_lime_sim] pixi shell-hook failed" >&2; exit 2; }
    eval "$HOOK"
    set -u
    python "$TUTORIAL" --backend twin --headless --out "$RUN_DIR" "${EXTRA[@]}" 2>&1 | tee "$LOG_FILE"
    STATUS=${PIPESTATUS[0]}
fi

# Convert any recorded .npz episodes into interactive 3D Rerun .rrd files for macOS browser viewing
PG_PY="$PWD/third_party/mujoco_playground/.venv/bin/python"
if [[ -x "$PG_PY" ]] && find "$RUN_DIR" -name '*.npz' -print -quit | grep -q .; then
    "$PG_PY" isaac-sim/tools/export_rerun.py "$RUN_DIR" || true
fi

echo "[isaac_lime_sim] outputs in $RUN_DIR:"
ls -lh "$RUN_DIR" | head -20
echo "[isaac_lime_sim] view .rrd recordings on macOS:"
echo "  sbatch --export=ALL,MODE=rerun,RUN_DIR=$RUN_DIR slurms/isaac_lime_view.sh"
exit "$STATUS"
