#!/bin/bash
#SBATCH --time=0-14:00:00
#SBATCH --nodes=1
# imv-gpu: default  # one node with 4 GPUs; many small runs share each GPU through CUDA MPS
#SBATCH --job-name=offline_actor_critic
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# SAC+BC, IQL and FQL of the offline actor-critic lesson (reinforcement_learning/offline_actor_critic/README.md)
# on two OGBench tasks. Each run is one process of the course script src/scripts/run.py. The job keeps the whole
# node busy: SLOTS processes share each GPU through CUDA MPS, and the next run starts when a slot is free.
# From the repository root:
#
#   bash reinforcement_learning/offline_actor_critic/install_env.sh          # one time, with internet
#   tools/submit.sh --test-only slurms/offline_actor_critic.sh
#   tools/submit.sh --time=01:00:00 --export=ALL,MODE=pilot slurms/offline_actor_critic.sh
#   tools/submit.sh slurms/offline_actor_critic.sh
#   tools/submit.sh --time=00:30:00 --export=ALL,MODE=report slurms/offline_actor_critic.sh
#
# Stages of MODE=full (a stopped job continues when you submit it again: each run resumes from its checkpoint):
#   check   the unit tests (tests/test_losses.py)
#   sweep   every alpha of the assignment PDF for each algorithm and task, with SELECT_SEEDS and REPORT_SEEDS
#   select  the best alpha of each (algorithm, task): mean success of the last 3 evaluations, SELECT_SEEDS only
#   report  report.py: the reported success rates come from REPORT_SEEDS of the selected alpha, seeds that the
#           selection did not see; results/summary.json, results/curves.csv, figures/
# MODE=pilot: check, then a 15,000-step throughput test with BENCH_LAYOUT (processes per GPU, with or without
# MPS) and its summary bench.json. MODE=report: only the select and report stages.
#
# Settings (environment variables):
#   MODE          full, pilot or report. Default full
#   OAC_ROOT      Default $IMV_DATA/offline_actor_critic: venv/, ogbench_data/, runs/
#   RUN_NAME      run folder $OAC_ROOT/runs/RUN_NAME. Default main (pilot: pilot_JOBID)
#   SLOTS         processes for each GPU at the same time. Default 24. The pilot measured about 2,270 training
#                 steps per second for one H200 with 16 and with 24 processes. With 44 processes for each GPU
#                 (176 processes on 128 cores) one GPU made about 1,250 steps per second.
#   MPS           1: start a CUDA MPS control daemon for the job, so the kernels of the processes on one GPU
#                 can run at the same time. Default 1
#   STEPS         training steps of each run. Default 1000000 (assignment PDF)
#   EVAL_EPISODES evaluation episodes at each evaluation. Default 50
#   EVAL_INTERVAL steps between evaluations. Default 100000
#   SELECT_SEEDS  Default "0 1"
#   REPORT_SEEDS  Default "10 11 12 13 14 15"
#   BENCH_LAYOUT  pilot only: one item for each GPU, "N:mps" or "N:plain". Default "8:mps 16:mps 24:mps 16:plain"
#   OUT_DIR       results folder. Default reinforcement_learning/offline_actor_critic/results
# The job writes nvidia-smi samples to RUN/gpu_util.csv and CPU samples to RUN/cpu_load.csv every 30 s.
# Each run writes TensorBoard event files below $TENSORBOARD_ROOT (default $IMV_DATA/tensorboard).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
JOB=${SLURM_JOB_ID:-manual$(date +%s)}
MODE=${MODE:-full}
LESSON=$REPO/reinforcement_learning/offline_actor_critic
OAC_ROOT=${OAC_ROOT:-$IMV_DATA/offline_actor_critic}
if [[ $MODE == pilot ]]; then RUN_NAME=${RUN_NAME:-pilot_$JOB}; else RUN_NAME=${RUN_NAME:-main}; fi
RUN=$OAC_ROOT/runs/$RUN_NAME
PY=$OAC_ROOT/venv/bin/python
SLOTS=${SLOTS:-24}
STEPS=${STEPS:-1000000}
EVAL_EPISODES=${EVAL_EPISODES:-50}
EVAL_INTERVAL=${EVAL_INTERVAL:-100000}
SELECT_SEEDS=${SELECT_SEEDS:-0 1}
REPORT_SEEDS=${REPORT_SEEDS:-10 11 12 13 14 15}
BENCH_LAYOUT=${BENCH_LAYOUT:-8:mps 16:mps 24:mps 16:plain}
OUT_DIR=${OUT_DIR:-$LESSON/results}

[[ -x $PY ]] || { echo "[oac] $PY is missing: run reinforcement_learning/offline_actor_critic/install_env.sh" >&2; exit 2; }
mkdir -p "$RUN" "$OUT_DIR" || exit 1
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
CORES=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
export OGBENCH_DATA_DIR=$OAC_ROOT/ogbench_data PYTHONPATH=$LESSON/src PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export MUJOCO_GL=egl WANDB_MODE=disabled TQDM_MININTERVAL=10
# torch.compile: one compile thread per process (many processes start at once), one cache for the job
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR=${TMPDIR:-/tmp}/inductor_oac_$JOB TRITON_CACHE_DIR=${TMPDIR:-/tmp}/triton_oac_$JOB

ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk 'END {print $NF}') || true
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "[oac] job $JOB mode $MODE on ${ALIAS:-node-unknown}: $NGPU x $GPU_NAME, $CORES cores, run folder $RUN"
cat >"$RUN/run_info_$JOB.json" <<EOF
{"job": "$JOB", "mode": "$MODE", "node": "${ALIAS:-node-unknown}", "gpu": "$GPU_NAME", "num_gpus": $NGPU,
 "cores": $CORES, "slots_per_gpu": $SLOTS, "mps": ${MPS:-1}, "steps": $STEPS, "eval_episodes": $EVAL_EPISODES,
 "eval_interval": $EVAL_INTERVAL, "select_seeds": "$SELECT_SEEDS", "report_seeds": "$REPORT_SEEDS",
 "started": "$(date -Is)"}
EOF

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 30 \
    >>"$RUN/gpu_util.csv" 2>/dev/null &
GPU_SAMPLER=$!
cpu_sampler() {  # busy share of all cores over each 30 s, from /proc/stat, and the 1-minute load average
    local A B
    [[ -s $RUN/cpu_load.csv ]] || echo "timestamp,cpu_busy_percent,load_1min" >"$RUN/cpu_load.csv"
    read -r -a A < <(grep '^cpu ' /proc/stat)
    while sleep 30; do
        read -r -a B < <(grep '^cpu ' /proc/stat)
        awk -v t="$(date -Is)" -v l="$(cut -d' ' -f1 /proc/loadavg)" \
            -v a="${A[*]}" -v b="${B[*]}" 'BEGIN {
                split(a, x); split(b, y); tot = 0; idle = 0
                for (i = 2; i <= 9; i++) tot += y[i] - x[i]
                idle = (y[5] - x[5]) + (y[6] - x[6])
                printf "%s,%.1f,%s\n", t, 100 * (tot - idle) / tot, l }' >>"$RUN/cpu_load.csv"
        A=("${B[@]}")
    done
}
cpu_sampler &
CPU_SAMPLER=$!
MPS_DIR=""
if [[ ${MPS:-1} == 1 && $MODE != report ]] && command -v nvidia-cuda-mps-control >/dev/null; then
    MPS_DIR=${TMPDIR:-/tmp}/mps_oac_$JOB
    mkdir -p "$MPS_DIR/pipe" "$MPS_DIR/log"
    export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
    if [[ $MODE == pilot ]]; then  # the "plain" GPUs of BENCH_LAYOUT stay outside MPS
        MPS_GPUS=$(i=0; for L in $BENCH_LAYOUT; do [[ $L == *:mps ]] && printf '%s,' $i; i=$((i + 1)); done)
        CUDA_VISIBLE_DEVICES=${MPS_GPUS%,} nvidia-cuda-mps-control -d || MPS_DIR=""
    else
        nvidia-cuda-mps-control -d || MPS_DIR=""
    fi
    [[ -n $MPS_DIR ]] && echo "[oac] CUDA MPS daemon started"
fi
cleanup() {
    [[ -n $MPS_DIR ]] && echo quit | nvidia-cuda-mps-control
    kill "$GPU_SAMPLER" "$CPU_SAMPLER" 2>/dev/null
}
trap cleanup EXIT

STATUS=0
run() {  # run NAME COMMAND...: one stage; a failure does not stop the next stage
    local NAME=$1 T0 CODE
    shift
    T0=$(date +%s)
    "$@"
    CODE=$?
    echo "[oac] stage $NAME: exit code $CODE after $(($(date +%s) - T0)) s"
    echo "{\"job\": \"$JOB\", \"stage\": \"$NAME\", \"exit\": $CODE, \"seconds\": $(($(date +%s) - T0))}" >>"$RUN/stages.jsonl"
    [[ $CODE -eq 0 ]] || STATUS=1
    return $CODE
}
EXP=(env -C "$RUN" "$PY" "$LESSON/experiments.py")

check() { (cd "$LESSON" && "$PY" -m pytest -q -p no:cacheprovider tests); }
launch() {  # launch PLAN SLOTS: CPU threads for each process = cores / all processes, at least 1
    local THREADS=$((CORES / (NGPU * $2)))
    ((THREADS < 1)) && THREADS=1
    "${EXP[@]}" launch --plan "$1" --gpus "$NGPU" --slots "$2" --threads "$THREADS"
}

if [[ $MODE != report ]]; then
    run check check
fi
if [[ $MODE == pilot ]]; then
    MAXN=$(for L in $BENCH_LAYOUT; do echo "${L%%:*}"; done | sort -n | tail -1)
    run plan "${EXP[@]}" plan-bench --layout "$BENCH_LAYOUT" --out "$RUN/plan_bench.jsonl"
    run bench launch "$RUN/plan_bench.jsonl" "$MAXN"
    run bench_summary "${EXP[@]}" bench-summary --run "$RUN" --out "$RUN/bench.json"
elif [[ $MODE == full ]]; then
    # shellcheck disable=SC2086  # the seed lists are words
    run plan_sweep "${EXP[@]}" plan-sweep --seeds $SELECT_SEEDS $REPORT_SEEDS --steps "$STEPS" \
        --eval-interval "$EVAL_INTERVAL" --eval-episodes "$EVAL_EPISODES" --out "$RUN/plan_sweep.jsonl"
    run sweep launch "$RUN/plan_sweep.jsonl" "$SLOTS"
fi
if [[ $MODE == full || $MODE == report ]]; then
    # shellcheck disable=SC2086  # the seed list is words
    run select "${EXP[@]}" select --exp "$RUN/exp" --seeds $SELECT_SEEDS --out "$RUN/selection.json"
    run report "$PY" "$LESSON/report.py" --run "$RUN" --out "$OUT_DIR" --fig "$LESSON/figures"
fi
echo "[oac] exit code $STATUS; run folder $RUN"
exit $STATUS
