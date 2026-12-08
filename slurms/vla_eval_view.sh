#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# imv-gpu: rtx  # RT cores for rendering (L40S, RTX 6000, A6000)
#SBATCH --job-name=vla_eval_view
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Closed-loop VLA evaluation & remote macOS viewing on a Slurm cluster.
# Co-hosts GR00T/VLA inference + simulation on one RTX node OR serves interactive
# browser views (Rerun 3D .rrd, Viser `urdf2vla view`, Isaac Sim WebRTC) over SSH.
#
# Modes (set via MODE=...):
#   rerun    (default) Serve Rerun 3D web viewer on :9100 for all .rrd files under
#            RUN_DIR (CPU only -> can run on a CPU node: --partition="$IMV_CPU_PARTITION" --constraint="").
#   viser    Run `urdf2vla view` (Viser 3D URDF/TCP/camera inspector) on :8080
#            (CPU only -> can run on a CPU node: --partition="$IMV_CPU_PARTITION" --constraint="").
#   eval     Run closed-loop `urdf2vla evaluate_vla` via Singularity (co-hosts
#            urdf2vla_gr00t.sif ZMQ server + urdf2vla_arena.sif RTX client, ~12.4 GB VRAM).
#   webrtc   Launch Isaac Lab Arena (`launch_sim --livestream`) inside Singularity
#            on RTX GPU for NVIDIA Isaac Sim WebRTC Streaming Client on macOS (:8211/:49100).
#
# Examples (from repository root). The first two read IMV_CPU_PARTITION: run "source tools/env.sh" in your shell first.
#   tools/submit.sh --partition="$IMV_CPU_PARTITION" --constraint="" --export=ALL,MODE=rerun,RUN_DIR=vla/outputs slurms/vla_eval_view.sh
#   tools/submit.sh --partition="$IMV_CPU_PARTITION" --constraint="" --export=ALL,MODE=viser,PROJECT=$HOME/vla_projects/franka slurms/vla_eval_view.sh
#   tools/submit.sh --export=ALL,MODE=eval,PROJECT=$HOME/vla_projects/franka,REPLAY=1 slurms/vla_eval_view.sh
#   tools/submit.sh --export=ALL,MODE=eval,PROJECT=$HOME/vla_projects/franka,MODEL=training/franka_demos/checkpoints/checkpoint-10000 slurms/vla_eval_view.sh
#   tools/submit.sh --export=ALL,MODE=webrtc,PROJECT=$HOME/vla_projects/franka slurms/vla_eval_view.sh
#
# The SSH commands use the submit host of the job, else CLUSTER_LOGIN of your site file.

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"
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
LOGIN_HOST=${SLURM_SUBMIT_HOST:-${CLUSTER_LOGIN:?set CLUSTER_LOGIN in your site file}}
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
    exec "$PG_PY" tools/serve_recordings.py "$RUN_DIR" --bind 0.0.0.0 --port "$PORT"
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
    echo "[vla_eval_view] On macOS run:  ssh -L 8211:${NODE}:8211 -L 49100:${NODE}:49100 ${USER}@${LOGIN_HOST}"
    echo "[vla_eval_view]   or helper:   ./vla/tools/vla_tunnel.sh ${NODE} webrtc ${LOGIN_HOST}"
    echo "[vla_eval_view] Connect NVIDIA Isaac Sim WebRTC Streaming Client -> 127.0.0.1"
    exec "$PG_PY" vla/tools/singularity_urdf2vla.py launch_sim --project "$PROJECT" --livestream
    ;;

*)
    echo "[vla_eval_view] Unknown MODE='$MODE'. Use rerun, viser, eval, or webrtc." >&2
    exit 2
    ;;
esac
