#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# GPU: RT cores for rendering (L40S, RTX 6000, A6000)
#SBATCH --job-name=isaac_lime_view
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Show recordings or a running simulation of the Lime lab on your own computer.
# Submit from the repository root. The Slurm log prints the node name and how to connect.
#
# Modes (MODE=...):
#   rerun     (default) Rerun web viewer for the .rrd files under RUN_DIR, port 9100. It needs no GPU.
#   webrtc    Isaac Sim 6.2 with its WebRTC stream, TCP port 49100 and UDP port 47998. Your computer must reach
#             the node directly: an SSH tunnel does not forward UDP.
#   novnc     RViz2 of ros2_jazzy_lime.sif in a browser, port 6080. The page asks for a password: each job makes
#             a new one and prints it in its log. Only you can read this log.
#   foxglove  foxglove_bridge of ros2_jazzy_lime.sif, port 8765
#
# Examples. The first one runs on a CPU node. It reads IMV_CPU_PARTITION from your shell.
#   sbatch --partition="$IMV_CPU_PARTITION" --constraint="" --export=ALL,MODE=rerun,RUN_DIR=isaac-sim/outputs slurms/isaac_lime_view.sh
#   sbatch --export=ALL,MODE=webrtc,TUTORIAL=third_party/turtlebot3-lime-isaac-sim/isaac/09_lidar_imu.py slurms/isaac_lime_view.sh
#   sbatch --export=ALL,MODE=novnc,ROS_LAUNCH="ros2 launch lime_isaac_bringup view_sensors.launch.py" slurms/isaac_lime_view.sh
#   sbatch --export=ALL,MODE=foxglove slurms/isaac_lime_view.sh
#
# The SSH commands use the submit host of the job, else CLUSTER_LOGIN of your shell.

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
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
LOGIN_HOST=${SLURM_SUBMIT_HOST:-${CLUSTER_LOGIN:?set CLUSTER_LOGIN in your shell}}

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
    exec "$PG_PY" shared/serve_recordings.py "$RUN_DIR" --bind 0.0.0.0 --port "$PORT"
    ;;

webrtc)
    echo "[isaac_lime_view] MODE=webrtc  tutorial=$TUTORIAL  node=$NODE"
    echo "[isaac_lime_view] Connect the Isaac Sim WebRTC Streaming Client to ${NODE} (TCP 49100, UDP 47998)."
    echo "[isaac_lime_view] An SSH tunnel does not forward UDP: your computer must reach the node directly."
    if [[ "$TUTORIAL" == isaac-sim/* ]]; then
        exec isaac-sim/singularity/run_isaac.sh "$TUTORIAL" --backend isaac --headless --livestream webrtc
    else
        exec isaac-sim/singularity/run_isaac.sh "$TUTORIAL" --headless \
            --enable omni.kit.livestream.app \
            --/exts/omni.kit.livestream.app/primaryStream/signalPort=49100 \
            --/exts/omni.kit.livestream.app/primaryStream/streamPort=47998
    fi
    ;;

novnc)
    VNC_PORT=${VNC_PORT:-6080}
    # VNC uses only the first 8 characters of a password. x11vnc reads this one from a file and deletes the file:
    # as an argument, "ps" would show it to every user of the node. run_ros.sh makes $HOME visible in the container.
    VNC_PASSWORD=$(tr -dc 'A-Za-z0-9' < /dev/urandom | head -c 8)
    VNC_PASSWORD_FILE=$(mktemp "$HOME/.vnc_password.XXXXXXXX") || exit 1
    echo "$VNC_PASSWORD" > "$VNC_PASSWORD_FILE" || exit 1
    [[ -f /proc/self/fd/1 ]] && chmod go= /proc/self/fd/1  # the log holds the password: close it for other users
    echo "[isaac_lime_view] MODE=novnc (RViz2 in macOS browser)  node=$NODE"
    echo "[isaac_lime_view] On macOS run:  ssh -L ${VNC_PORT}:${NODE}:${VNC_PORT} ${USER}@${LOGIN_HOST}"
    echo "[isaac_lime_view] Then open:     http://localhost:${VNC_PORT}/vnc.html"
    echo "[isaac_lime_view] Password:      ${VNC_PASSWORD}"
    exec isaac-sim/singularity/run_ros.sh bash -c "
        export DISPLAY=:99
        Xvfb :99 -screen 0 1600x900x24 &
        sleep 2
        fluxbox &
        x11vnc -display :99 -forever -localhost -passwdfile 'rm:${VNC_PASSWORD_FILE}' -rfbport 5900 -shared &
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
