#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# imv-gpu: rtx  # RT cores for rendering (L40S, RTX 6000, A6000)
#SBATCH --job-name=isaac_lime_view
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Serve heavy cluster simulation & recordings to a remote macOS notebook.
# Submit from the repository root, read the node name in the Slurm log, then
# run the printed SSH tunnel command on your MacBook.
#
# Modes (set via MODE=...):
#   rerun    (default) Serve interactive 3D Rerun web viewer for all .rrd files
#            under RUN_DIR (works immediately, no GPU rendering required ->
#            can even run on a CPU node, see the first example).
#   webrtc   Run Isaac Sim 6.2 headless inside Singularity with Omniverse WebRTC
#            LiveStream on ports 8211 & 49100 (connect with NVIDIA Isaac Sim
#            WebRTC Streaming Client on macOS).
#   novnc    Start Xvfb + fluxbox + x11vnc + noVNC (port 6080) inside
#            ros2_jazzy_lime.sif and launch RViz2 (open in macOS Safari/Chrome).
#   foxglove Start ros2_jazzy_lime.sif + foxglove_bridge on port 8765 (open in
#            Foxglove Studio on macOS -> ws://localhost:8765).
#
# Examples. The first one runs on a CPU node. It reads IMV_CPU_PARTITION: run "source tools/env.sh" in your shell first.
#   tools/submit.sh --partition="$IMV_CPU_PARTITION" --constraint="" --export=ALL,MODE=rerun,RUN_DIR=isaac-sim/outputs slurms/isaac_lime_view.sh
#   tools/submit.sh --export=ALL,MODE=webrtc,TUTORIAL=third_party/turtlebot3-lime-isaac-sim/isaac/09_lidar_imu.py slurms/isaac_lime_view.sh
#   tools/submit.sh --export=ALL,MODE=novnc,ROS_LAUNCH="ros2 launch lime_isaac_bringup view_sensors.launch.py" slurms/isaac_lime_view.sh
#   tools/submit.sh --export=ALL,MODE=foxglove slurms/isaac_lime_view.sh
#
# The SSH commands use the submit host of the job, else CLUSTER_LOGIN of your site file.

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"
[[ -f pixi.toml && -d isaac-sim ]] || {
    echo "[isaac_lime_view] $PWD is not this repository. Submit from the repository root." >&2
    exit 2
}

MODE=${MODE:-rerun}
RUN_DIR=${RUN_DIR:-$PWD/isaac-sim/outputs}
TUTORIAL=${TUTORIAL:-third_party/turtlebot3-lime-isaac-sim/isaac/09_lidar_imu.py}
ROS_LAUNCH=${ROS_LAUNCH:-"ros2 launch lime_isaac_bringup view_robot.launch.py"}
PORT=${PORT:-9100}
NODE=$(hostname -f)
LOGIN_HOST=${SLURM_SUBMIT_HOST:-${CLUSTER_LOGIN:?set CLUSTER_LOGIN in your site file}}

set -u

case "$MODE" in
rerun)
    PG_PY="$PWD/third_party/mujoco_playground/.venv/bin/python"
    [[ -x "$PG_PY" ]] || {
        echo "[isaac_lime_view] rerun-sdk python missing at $PG_PY" >&2
        exit 2
    }
    mkdir -p "$RUN_DIR"
    "$PG_PY" isaac-sim/tools/export_rerun.py "$RUN_DIR" || true
    echo "[isaac_lime_view] MODE=rerun  root=$RUN_DIR  node=$NODE"
    echo "[isaac_lime_view] On macOS run:  ssh -L ${PORT}:${NODE}:${PORT} ${USER}@${LOGIN_HOST}"
    echo "[isaac_lime_view]   or helper:   ./isaac-sim/tools/macos_tunnel.sh ${NODE} rerun ${LOGIN_HOST}"
    echo "[isaac_lime_view] Then open:     http://localhost:${PORT}"
    exec "$PG_PY" tools/serve_recordings.py "$RUN_DIR" --bind 0.0.0.0 --port "$PORT"
    ;;

webrtc)
    echo "[isaac_lime_view] MODE=webrtc  tutorial=$TUTORIAL  node=$NODE"
    echo "[isaac_lime_view] On macOS run:  ssh -L 8211:${NODE}:8211 -L 49100:${NODE}:49100 ${USER}@${LOGIN_HOST}"
    echo "[isaac_lime_view]   or helper:   ./isaac-sim/tools/macos_tunnel.sh ${NODE} webrtc ${LOGIN_HOST}"
    echo "[isaac_lime_view] Then connect NVIDIA Isaac Sim WebRTC Streaming Client to 127.0.0.1"
    if [[ "$TUTORIAL" == isaac-sim/* ]]; then
        exec isaac-sim/singularity/run_isaac.sh "$TUTORIAL" --backend isaac --headless --livestream webrtc
    else
        exec isaac-sim/singularity/run_isaac.sh "$TUTORIAL" --headless \
            --/app/livestream/enabled=true --/app/livestream/port=49100
    fi
    ;;

novnc)
    VNC_PORT=${VNC_PORT:-6080}
    echo "[isaac_lime_view] MODE=novnc (RViz2 in macOS browser)  node=$NODE"
    echo "[isaac_lime_view] On macOS run:  ssh -L ${VNC_PORT}:${NODE}:${VNC_PORT} ${USER}@${LOGIN_HOST}"
    echo "[isaac_lime_view] Then open:     http://localhost:${VNC_PORT}/vnc.html"
    exec isaac-sim/singularity/run_ros.sh bash -c "
        export DISPLAY=:99
        Xvfb :99 -screen 0 1600x900x24 &
        sleep 2
        fluxbox &
        x11vnc -display :99 -forever -nopw -rfbport 5900 -shared &
        websockify --web=/usr/share/novnc ${VNC_PORT} localhost:5900 &
        sleep 1
        ${ROS_LAUNCH}
    "
    ;;

foxglove)
    FG_PORT=${FG_PORT:-8765}
    echo "[isaac_lime_view] MODE=foxglove  node=$NODE"
    echo "[isaac_lime_view] On macOS run:  ssh -L ${FG_PORT}:${NODE}:${FG_PORT} ${USER}@${LOGIN_HOST}"
    echo "[isaac_lime_view] Then in Foxglove Studio open: ws://localhost:${FG_PORT}"
    exec isaac-sim/singularity/run_ros.sh ros2 launch foxglove_bridge foxglove_bridge_launch.xml port:=${FG_PORT}
    ;;

*)
    echo "[isaac_lime_view] Unknown MODE='$MODE'. Use rerun, webrtc, novnc, or foxglove." >&2
    exit 2
    ;;
esac
