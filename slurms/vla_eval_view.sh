#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# GPU: RT cores for rendering (L40S, RTX 6000, A6000)
#SBATCH --job-name=vla_eval_view
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Show VLA recordings on your own computer, or evaluate a policy in closed loop on an RTX node.
# Submit from the repository root. The Slurm log prints the node name and how to connect.
#
# Modes (MODE=...):
#   rerun    (default) Rerun web viewer for the .rrd files under RUN_DIR, port 9100. It needs no GPU.
#   viser    `urdf2vla view`: robot, TCP and cameras of PROJECT in 3D, port 8080. It needs no GPU.
#   eval     `urdf2vla evaluate_vla`: the GR00T server (urdf2vla_gr00t.sif) and the simulator (urdf2vla_arena.sif)
#            on one GPU. The upstream guide measures 12.4 GB of GPU memory.
#   webrtc   Isaac Lab Arena (`launch_sim --livestream`) with its WebRTC stream, TCP port 49100 and UDP port 47998.
#            Your computer must reach the node directly: an SSH tunnel does not forward UDP.
#
# Examples. The first two run on a CPU node. They read IMV_CPU_PARTITION from your shell.
#   sbatch --partition="$IMV_CPU_PARTITION" --constraint="" --export=ALL,MODE=rerun,RUN_DIR=vla/outputs slurms/vla_eval_view.sh
#   sbatch --partition="$IMV_CPU_PARTITION" --constraint="" --export=ALL,MODE=viser,PROJECT=$HOME/vla_projects/franka slurms/vla_eval_view.sh
#   sbatch --export=ALL,MODE=eval,PROJECT=$HOME/vla_projects/franka,REPLAY=1 slurms/vla_eval_view.sh
#   sbatch --export=ALL,MODE=eval,PROJECT=$HOME/vla_projects/franka,MODEL=training/franka_demos/checkpoints/checkpoint-10000 slurms/vla_eval_view.sh
#   sbatch --export=ALL,MODE=webrtc,PROJECT=$HOME/vla_projects/franka slurms/vla_eval_view.sh
#
# The SSH commands use the submit host of the job, else CLUSTER_LOGIN of your shell.

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
[[ -f pixi.toml && -d vla ]] || {
    echo "[vla_eval_view] $PWD is not this repository. Submit from the repository root." >&2
    exit 2
}

MODE=${MODE:-rerun}
RUN_DIR=${RUN_DIR:-$PWD/vla/outputs}
PROJECT=${PROJECT:-$HOME/vla_projects/franka}
DATASET=${DATASET:-demos}
MODEL=${MODEL:-}
REPLAY=${REPLAY:-0}
EPISODES=${EPISODES:-20}
PORT=${PORT:-9100}
VISER_PORT=${VISER_PORT:-8080}
NODE=$(hostname -f)
LOGIN_HOST=${SLURM_SUBMIT_HOST:-${CLUSTER_LOGIN:?set CLUSTER_LOGIN in your shell}}
PG_PY="$PWD/third_party/mujoco_playground/.venv/bin/python"
NEWTON_PY="$PWD/.pixi/envs/newton/bin/python"

set -u

case "$MODE" in
rerun)
    [[ -x "$PG_PY" ]] || { echo "[vla_eval_view] rerun-sdk python missing at $PG_PY" >&2; exit 2; }
    mkdir -p "$RUN_DIR"
    "$PG_PY" vla/tools/export_rerun.py "$RUN_DIR" || true
    echo "[vla_eval_view] MODE=rerun  root=$RUN_DIR  node=$NODE"
    echo "[vla_eval_view] On macOS run:  ssh -L ${PORT}:${NODE}:${PORT} ${USER}@${LOGIN_HOST}"
    echo "[vla_eval_view]   or helper:   ./vla/tools/vla_tunnel.sh ${NODE} rerun ${LOGIN_HOST}"
    echo "[vla_eval_view] Then open:     http://localhost:${PORT}"
    exec "$PG_PY" shared/serve_recordings.py "$RUN_DIR" --bind 0.0.0.0 --port "$PORT"
    ;;

viser)
    echo "[vla_eval_view] MODE=viser (urdf2vla view)  project=$PROJECT  node=$NODE"
    echo "[vla_eval_view] On macOS run:  ssh -L ${VISER_PORT}:${NODE}:${VISER_PORT} ${USER}@${LOGIN_HOST}"
    echo "[vla_eval_view]   or helper:   ./vla/tools/vla_tunnel.sh ${NODE} viser ${LOGIN_HOST}"
    echo "[vla_eval_view] Then open:     http://localhost:${VISER_PORT}"
    PY_VIEW=$([[ -x "$NEWTON_PY" ]] && echo "$NEWTON_PY" || echo "$PG_PY")
    exec env PYTHONPATH="$PWD/third_party/urdf2vla/src:${PYTHONPATH:-}" \
        "$PY_VIEW" -m urdf2vla.cli view --project "$PROJECT" --port "$VISER_PORT"
    ;;

eval)
    echo "[vla_eval_view] MODE=eval  project=$PROJECT  episodes=$EPISODES  node=$NODE"
    echo "[vla_eval_view] gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)"
    EVAL_ARGS=(--project "$PROJECT" --dataset "$DATASET" --episodes "$EPISODES" --video)
    if [[ "$REPLAY" == "1" ]]; then
        EVAL_ARGS+=(--replay)
    elif [[ -n "$MODEL" ]]; then
        EVAL_ARGS+=(--model "$MODEL")
    else
        echo "[vla_eval_view] Set MODEL=<ckpt_dir> or REPLAY=1 for MODE=eval." >&2
        exit 2
    fi
    exec "$PG_PY" vla/tools/singularity_urdf2vla.py evaluate_vla "${EVAL_ARGS[@]}"
    ;;

webrtc)
    echo "[vla_eval_view] MODE=webrtc  project=$PROJECT  node=$NODE"
    echo "[vla_eval_view] Connect the Isaac Sim WebRTC Streaming Client to ${NODE} (TCP 49100, UDP 47998)."
    echo "[vla_eval_view] An SSH tunnel does not forward UDP: your computer must reach the node directly."
    exec "$PG_PY" vla/tools/singularity_urdf2vla.py launch_sim --project "$PROJECT" --livestream
    ;;

*)
    echo "[vla_eval_view] Unknown MODE='$MODE'. Use rerun, viser, eval, or webrtc." >&2
    exit 2
    ;;
esac
