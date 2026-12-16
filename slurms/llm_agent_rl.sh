#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
# imv-gpu: default  # one node with 4 GPUs; RUNS_PER_GPU training runs share each GPU
#SBATCH --job-name=llm_agent_rl
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# PPO with a learned critic against GRPO without a critic for an LLM agent in the multi-turn grid task of the
# LLM agent lesson (reinforcement_learning/llm_agent_rl/README.md). Each run is one process of agent_rl.py.
# The runs go in waves: RUNS_PER_GPU runs share each GPU, so the whole node works.
# From the repository root:
#
#   bash reinforcement_learning/llm_agent_rl/install_env.sh                  # one time, with internet
#   tools/submit.sh --test-only slurms/llm_agent_rl.sh
#   tools/submit.sh --time=01:00:00 --export=ALL,MODE=pilot slurms/llm_agent_rl.sh
#   tools/submit.sh slurms/llm_agent_rl.sh
#   tools/submit.sh --time=00:20:00 --export=ALL,MODE=report slurms/llm_agent_rl.sh
#
# Stages: check (the unit tests on the CPU, with the real tokenizer), train (all runs in parallel), report
# (report.py: results/summary.json and figures/). MODE=pilot runs check and train with PILOT_UPDATES updates.
#
# Settings (environment variables):
#   MODE          full, pilot or report. Default full
#   LAR_ROOT      Default $IMV_DATA/llm_agent_rl: venv/, hf_home/, runs/
#   RUN_NAME      run folder $LAR_ROOT/runs/RUN_NAME. Default main (pilot: pilot_JOBID)
#   MODEL_REPO    Default Qwen/Qwen2.5-0.5B-Instruct
#   MODEL_REV     Default 7ae557604adf67be50417f59c2c2f167def9a775 (the pin of install_env.sh)
#   METHODS       Default "ppo grpo"
#   SEEDS         Default "0 1 2 3 4 5 6 7 8 9 10 11"
#   RUNS_PER_GPU  Default 3 (75 to 80 % of the memory of an H200 in the pilot): 24 runs in 2 waves of 12
#   UPDATES       updates of each run. Default 100
#   PILOT_UPDATES Default 12
#   PILOT_SEEDS   Default "0 1 2 3 4 5": one wave
#   TRAIN_ARGS    more options for agent_rl.py, the same for every run. Default
#                 "--starts 32 --group 8 --minibatch 64 --micro 24 --eval-every 10 --eval-episodes 200"
#   DETERMINISTIC 1: --deterministic for every run, an exact repeat on the same GPU type. Default 0
#   SAVE_SEEDS    seeds whose final policy the job keeps (bfloat16, 1.0 GB each). Default "": none. The runs write
#                 it to /dev/shm first. After the training, the job copies it to RUN/weights/METHOD_seedK.
#   TAG           suffix of the TensorBoard folders, for a second run of the same seeds (give it its own RUN_NAME)
#   OUT_DIR       results folder. Default reinforcement_learning/llm_agent_rl/results
#   FIG_DIR       figures folder. Default reinforcement_learning/llm_agent_rl/figures
#   HOST_NOTE     free text for run_info.json, for example the other work on the same GPUs. Default empty
# The job writes nvidia-smi samples to RUN/gpu_util.csv and CPU samples to RUN/cpu_load.csv every 30 s.
# Each run writes TensorBoard event files below $TENSORBOARD_ROOT (default $IMV_DATA/tensorboard).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
JOB=${SLURM_JOB_ID:-manual$(date +%s)}
MODE=${MODE:-full}
LESSON=$REPO/reinforcement_learning/llm_agent_rl
LAR_ROOT=${LAR_ROOT:-$IMV_DATA/llm_agent_rl}
if [[ $MODE == pilot ]]; then RUN_NAME=${RUN_NAME:-pilot_$JOB}; else RUN_NAME=${RUN_NAME:-main}; fi
RUN=$LAR_ROOT/runs/$RUN_NAME
PY=$LAR_ROOT/venv/bin/python
MODEL_REPO=${MODEL_REPO:-Qwen/Qwen2.5-0.5B-Instruct}
MODEL_REV=${MODEL_REV:-7ae557604adf67be50417f59c2c2f167def9a775}
METHODS=${METHODS:-ppo grpo}
SEEDS=${SEEDS:-0 1 2 3 4 5 6 7 8 9 10 11}
RUNS_PER_GPU=${RUNS_PER_GPU:-3}
UPDATES=${UPDATES:-100}
[[ $MODE == pilot ]] && UPDATES=${PILOT_UPDATES:-12} SEEDS=${PILOT_SEEDS:-0 1 2 3 4 5}
TRAIN_ARGS=${TRAIN_ARGS:---starts 32 --group 8 --minibatch 64 --micro 24 --eval-every 10 --eval-episodes 200}
OUT_DIR=${OUT_DIR:-$LESSON/results}
FIG_DIR=${FIG_DIR:-$LESSON/figures}
TAG=${TAG:-}
SHM=/dev/shm/llm_agent_rl_$JOB
[[ ${DETERMINISTIC:-0} == 1 ]] && TRAIN_ARGS+=" --deterministic"
[[ -n $TAG ]] && TRAIN_ARGS+=" --tag $TAG"

[[ -x $PY ]] || { echo "[lar] $PY is missing: run reinforcement_learning/llm_agent_rl/install_env.sh" >&2; exit 2; }
export HF_HOME=$LAR_ROOT/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
MODEL=$("$PY" -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL_REPO', revision='$MODEL_REV', local_files_only=True))") \
    || { echo "[lar] $MODEL_REPO@$MODEL_REV is not in $HF_HOME: run install_env.sh" >&2; exit 2; }
export LLM_AGENT_RL_MODEL=$MODEL
mkdir -p "$RUN" "$OUT_DIR" || exit 1
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
CORES=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)

ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk 'END {print $NF}') || true
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "[lar] job $JOB mode $MODE on ${ALIAS:-node-unknown}: $NGPU x $GPU_NAME, $CORES cores, run folder $RUN"
cat >"$RUN/run_info_$JOB.json" <<EOF
{"job": "$JOB", "mode": "$MODE", "node": "${ALIAS:-node-unknown}", "gpu": "$GPU_NAME", "num_gpus": $NGPU,
 "cores": $CORES, "model": "$MODEL_REPO", "revision": "$MODEL_REV", "methods": "$METHODS", "seeds": "$SEEDS",
 "runs_per_gpu": $RUNS_PER_GPU, "updates": $UPDATES, "train_args": "$TRAIN_ARGS", "host_note": "${HOST_NOTE:-}",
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
        awk -v t="$(date -Is)" -v l="$(cut -d' ' -f1 /proc/loadavg)" -v a="${A[*]}" -v b="${B[*]}" 'BEGIN {
            split(a, x); split(b, y); tot = 0
            for (i = 2; i <= 9; i++) tot += y[i] - x[i]
            idle = (y[5] - x[5]) + (y[6] - x[6])
            printf "%s,%.1f,%s\n", t, 100 * (tot - idle) / tot, l }' >>"$RUN/cpu_load.csv"
        A=("${B[@]}")
    done
}
cpu_sampler &
CPU_SAMPLER=$!
trap 'kill $GPU_SAMPLER $CPU_SAMPLER 2>/dev/null; rm -rf "$SHM"' EXIT

STATUS=0
run() {  # run NAME COMMAND...: one stage; a failure does not stop the next stage
    local NAME=$1 T0 CODE
    shift
    T0=$(date +%s)
    "$@"
    CODE=$?
    echo "[lar] stage $NAME: exit code $CODE after $(($(date +%s) - T0)) s"
    echo "{\"job\": \"$JOB\", \"stage\": \"$NAME\", \"exit\": $CODE, \"seconds\": $(($(date +%s) - T0))}" >>"$RUN/stages.jsonl"
    [[ $CODE -eq 0 ]] || STATUS=1
    return $CODE
}

check() { (cd "$LESSON" && CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q -p no:cacheprovider tests); }

train_all() {  # waves of NGPU x RUNS_PER_GPU runs; in a wave, run i goes to GPU (i + i / NGPU) mod NGPU
    local RUNS=() PIDS I W G D SAVE CODE=0 THREADS WAVE=$((NGPU * RUNS_PER_GPU))
    for S in $SEEDS; do for M in $METHODS; do RUNS+=("$M $S"); done; done
    THREADS=$((CORES / WAVE))
    for ((W = 0; W < ${#RUNS[@]}; W += WAVE)); do
        PIDS=()
        for ((I = 0; I < WAVE && W + I < ${#RUNS[@]}; I++)); do
            read -r M S <<<"${RUNS[W + I]}"
            G=$(((I + I / NGPU) % NGPU))
            D=$RUN/$M/seed$S
            mkdir -p "$D"
            SAVE=()
            [[ " ${SAVE_SEEDS:-} " == *" $S "* ]] && SAVE=(--save-weights "$SHM/${M}_seed$S")
            # shellcheck disable=SC2086  # TRAIN_ARGS is a list of options
            CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=$THREADS "$PY" "$LESSON/agent_rl.py" --method "$M" \
                --seed "$S" --model "$MODEL" --updates "$UPDATES" --out "$D" $TRAIN_ARGS "${SAVE[@]}" \
                >"$D/train.log" 2>&1 &
            PIDS+=($!)
            echo "[lar] wave $((W / WAVE + 1)): $M seed $S on GPU $G"
        done
        for P in "${PIDS[@]}"; do wait "$P" || CODE=1; done
    done
    return $CODE
}

if [[ $MODE != report ]]; then
    run check check
    run train train_all
    if [[ -d $SHM ]]; then mkdir -p "$RUN/weights" && run keep_weights cp -r "$SHM/." "$RUN/weights/"; fi
fi
if [[ $MODE != pilot ]]; then
    run report "$PY" "$LESSON/report.py" --run "$RUN" --out "$OUT_DIR" --fig "$FIG_DIR"
fi
echo "[lar] exit code $STATUS; run folder $RUN"
exit $STATUS
