#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=playground_view
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Show a trained MuJoCo Playground policy in a browser. Submit from the
# repository root.
#
#   tools/submit.sh --export=ALL,ENV_NAME=SO101PickCube slurms/playground_view.sh
#   tools/submit.sh --export=ALL,MODE=record,NUM_EPISODES=5 slurms/playground_view.sh
#
# Variables:
#   MODE          play (default) or record.
#                 play:   serve the live web viewer of rl/rsl_rl/play.py on PORT
#                         until the time limit. The job log prints the ssh
#                         tunnel command (login host: the submit host of the
#                         job, else CLUSTER_LOGIN of your site file).
#                 record: run the SO-101 vision policy in plain MuJoCo
#                         (deploy/run.py --mode=sim --impl=cpp), write one MCAP
#                         file for each episode, convert each file to a Rerun
#                         .rrd recording. Needs a SO101PickCubeVision run.
#   ENV_NAME      environment id for play. Default SO101PickCube.
#   RUN           run directory with model_*.pt. Default: the newest run of
#                 ENV_NAME (play) or of SO101PickCubeVision (record).
#   PORT          web viewer port, default 8080
#   NUM_EPISODES  episodes to record, default 3
#   LOG_ROOT      parent of the run directories. Default $HOME/rslrl_logs
#
# View a .rrd file in a browser, on a machine with the file:
#   third_party/mujoco_playground/.venv/bin/rerun FILE.rrd --web-viewer

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"
PG=$PWD/third_party/mujoco_playground
[[ -x $PG/.venv/bin/python ]] || {
    echo "[view] $PG/.venv is missing. See slurms/playground_rl.sh." >&2
    exit 2; }

MODE=${MODE:-play}
ENV_NAME=${ENV_NAME:-SO101PickCube}
PORT=${PORT:-8080}
NUM_EPISODES=${NUM_EPISODES:-3}
LOG_ROOT=${LOG_ROOT:-$HOME/rslrl_logs}
[[ $MODE == record ]] && RUN_ENV=SO101PickCubeVision || RUN_ENV=$ENV_NAME
RUN=${RUN:-$(ls -dt "$LOG_ROOT/$RUN_ENV"/seed* 2>/dev/null | head -1)}

set -u

ls "$RUN"/model_*.pt >/dev/null 2>&1 || {
    echo "[view] no model_*.pt in '$RUN'. Train $RUN_ENV first, or set RUN." >&2
    exit 2; }

export MUJOCO_GL=${MUJOCO_GL:-egl}
WP_CACHE=${WP_CACHE:-$HOME/.cache/wp_kernel_cache}
mkdir -p "$WP_CACHE"
cd "$PG" || exit 1

case $MODE in
play)
    echo "[view] play env=$ENV_NAME run=$RUN"
    echo "[view] on your laptop:  ssh -L $PORT:$(hostname -f):$PORT ${SLURM_SUBMIT_HOST:-${CLUSTER_LOGIN:?set CLUSTER_LOGIN in your site file}}"
    echo "[view] then open:       http://localhost:$PORT"
    .venv/bin/python -m mujoco_playground.rl.rsl_rl.play \
        --env="$ENV_NAME" \
        --resume_path="$RUN" \
        --wp_kernel_cache_dir="$WP_CACHE" \
        --gfx=web \
        --port="$PORT"
    ;;
record)
    OUT=$RUN/episodes
    mkdir -p "$OUT"
    echo "[view] record run=$RUN episodes=$NUM_EPISODES out=$OUT"
    .venv/bin/python -m mujoco_playground.tasks.manipulation.pick_cube.so101.deploy.run \
        --mode=sim \
        --impl=cpp \
        --noviewer \
        --num_episodes="$NUM_EPISODES" \
        --mcap_log_dir="$OUT" \
        --checkpoint="$RUN" || exit 1
    N=0
    while IFS= read -r -d '' F; do
        .venv/bin/python -m mujoco_playground.real.view_log --file="$F" --save="${F%.mcap}.rrd" || exit 1
        N=$(( N + 1 ))
    done < <(find "$OUT" -name '*.mcap' -print0)
    (( N > 0 )) || { echo "[view] deploy wrote no MCAP file in $OUT" >&2; exit 1; }
    echo "[view] $N recordings:"; find "$OUT" -name '*.rrd'
    ;;
*)
    echo "[view] MODE=$MODE is not valid. Use play or record." >&2
    exit 2
    ;;
esac
