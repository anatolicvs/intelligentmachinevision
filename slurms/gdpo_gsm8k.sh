#!/bin/bash
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
# imv-gpu: default  # 1, 2, 4 or 8 GPUs with 40 GB or more; the script uses every GPU of the node
#SBATCH --job-name=gdpo_gsm8k
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The GSM8K reproduction of the GDPO lesson (reinforcement_learning/gdpo/README.md): upstream TRL GRPO and GDPO
# on Qwen2.5-1.5B-Instruct, one epoch of the GSM8K train split, three rewards (correctness, integer, format).
# It runs the upstream script trl-GDPO/open-r1/src/open_r1/gsm8k.py with the upstream recipes, unchanged, from a
# `git archive` copy of third_party/GDPO at commit 4ad86b4. Then it scores the base model and both trained models
# on the GSM8K test split (gsm8k_eval.py, ours) and writes the result files (gsm8k_report.py, ours).
# The node is used whole: each training run uses all GPUs (accelerate, DeepSpeed ZeRO-3), and the three evaluations
# run in parallel, one process per GPU. nvidia-smi samples every GPU each 30 s into RUN/gpu_util.csv.
#
# Install one time, on a machine with internet: bash reinforcement_learning/gdpo/install_gsm8k_env.sh
# Submit from the repository root:
#
#   tools/submit.sh --export=ALL,MODE=smoke slurms/gdpo_gsm8k.sh
#   tools/submit.sh slurms/gdpo_gsm8k.sh
#   MODE=eval FROM_JOB=JOBID EXTRA_STOP='<|endoftext|>' SAMPLES=16 tools/submit.sh slurms/gdpo_gsm8k.sh
#
# Changes against the upstream command (third_party/GDPO/trl-GDPO/open-r1/run_gsm8k_gdpo.sh), all on the command
# line, none in a file:
#   --num_processes NGPU                   upstream: 8 (recipes/accelerate_configs/zero3.yaml)
#   --gradient_accumulation_steps 32/NGPU  upstream: 4 with 8 GPUs. 32/NGPU keeps 512 completions (32 prompts x 16)
#                                          in each optimizer step and in each GDPO batch normalization
#   --output_dir RUN/METHOD/model          upstream: a folder below the working directory
#   WANDB_MODE=offline                     upstream reports to an online wandb project
#   smoke mode only: --max_steps 2 --save_strategy no, and 32 test questions
#
#   MODE      smoke, full or eval. Default full. eval: no training; score the base model and the trained models of
#             the run FROM_JOB again (results in reinforcement_learning/gdpo/results/reeval)
#   FROM_JOB  eval mode: the job id of the training run
#   EXTRA_STOP  a special token that also ends an answer in the evaluation (gsm8k_eval.py --extra-stop). Default none
#   SAMPLES   sampled answers for each test question. Default 4
#   SEED_CHECK  1: also score the base model with --shared-seed (one vLLM seed for all questions), on a free GPU
#   METHODS   Default "grpo gdpo"
#   NGPU      Default: all GPUs of the node (1, 2, 4 or 8)
#   GDPO_ROOT Default $IMV_DATA/gdpo (venv/, src/, hf_home/, runs/)
#   OUT_DIR   result files. Default reinforcement_learning/gdpo/results (smoke: .../results/smoke)

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual$(date +%s)}
MODE=${MODE:-full}
METHODS=${METHODS:-grpo gdpo}
GDPO_ROOT=${GDPO_ROOT:-$IMV_DATA/gdpo}
SRC=$GDPO_ROOT/src
VENV=$GDPO_ROOT/venv
RUN=$GDPO_ROOT/runs/$JOB
OPENR1=$SRC/trl-GDPO/open-r1
MODELS_RUN=$RUN
if [[ $MODE == smoke ]]; then
    OUT_DIR=${OUT_DIR:-$REPO/reinforcement_learning/gdpo/results/smoke}; FIG=$OUT_DIR/gsm8k_rewards.png
elif [[ $MODE == eval ]]; then
    MODELS_RUN=$GDPO_ROOT/runs/${FROM_JOB:?eval mode needs FROM_JOB}
    OUT_DIR=${OUT_DIR:-$REPO/reinforcement_learning/gdpo/results/reeval}; FIG=$OUT_DIR/gsm8k_rewards.png
else
    OUT_DIR=${OUT_DIR:-$REPO/reinforcement_learning/gdpo/results}; FIG=$REPO/reinforcement_learning/gdpo/figures/gsm8k_rewards.png
fi

[[ -x $VENV/bin/python ]] || { echo "[gdpo_gsm8k] $VENV is missing: run reinforcement_learning/gdpo/install_gsm8k_env.sh" >&2; exit 2; }
[[ $(cat "$SRC/.commit" 2>/dev/null) == 4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115 ]] \
    || { echo "[gdpo_gsm8k] $SRC is not the pinned upstream commit" >&2; exit 2; }
GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
NGPU=${NGPU:-$GPUS}
case $NGPU in 1|2|4|8) ;; *) echo "[gdpo_gsm8k] need 1, 2, 4 or 8 GPUs, found $GPUS" >&2; exit 2;; esac
GA=$((32 / NGPU))
mkdir -p "$RUN" "$OUT_DIR"

export PATH=$VENV/bin:$PATH
export HF_HOME=$GDPO_ROOT/hf_home
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # model and data are on disk
export WANDB_MODE=offline WANDB_DISABLE_CODE=true
export VLLM_CACHE_ROOT=$GDPO_ROOT/vllm_cache
export TRITON_CACHE_DIR=${TMPDIR:-/tmp}/triton_gdpo_$JOB
export TORCHINDUCTOR_CACHE_DIR=${TMPDIR:-/tmp}/inductor_gdpo_$JOB
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NGPU - 1)))

ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk 'END {print $NF}') || true
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "[gdpo_gsm8k] job $JOB mode $MODE on ${ALIAS:-node-unknown}: $NGPU x $GPU_NAME, gradient accumulation $GA"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>/dev/null
cat >"$RUN/run_info.json" <<EOF
{"job": "$JOB", "mode": "$MODE", "from_job": "${FROM_JOB:-}", "extra_stop": "${EXTRA_STOP:-}", "samples": ${SAMPLES:-4},
 "seed_check": ${SEED_CHECK:-0},
 "node": "${ALIAS:-node-unknown}", "gpu": "$GPU_NAME", "num_gpus": $NGPU,
 "gradient_accumulation_steps": $GA, "per_device_train_batch_size": 16, "num_generations": 16,
 "upstream_commit": "$(cat "$SRC/.commit")", "started": "$(date -Is)"}
EOF

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 >"$RUN/gpu_util.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

STATUS=0
run() {  # run NAME COMMAND...: one stage; a failure does not stop the next stage
    local NAME=$1 T0 CODE
    shift
    T0=$(date +%s)
    "$@"
    CODE=$?
    echo "[gdpo_gsm8k] stage $NAME: exit code $CODE after $(($(date +%s) - T0)) s"
    echo "{\"stage\": \"$NAME\", \"exit\": $CODE, \"seconds\": $(($(date +%s) - T0))}" >>"$RUN/stages.jsonl"
    [[ $CODE -eq 0 ]] || STATUS=1
    return $CODE
}

train() {  # train METHOD
    local M=$1 EXTRA=()
    [[ $MODE == smoke ]] && EXTRA=(--max_steps 2 --save_strategy no)
    mkdir -p "$RUN/$M" && cd "$RUN/$M" || return 1
    WANDB_DIR=$RUN/$M accelerate launch --config_file "$OPENR1/recipes/accelerate_configs/zero3.yaml" \
        --num_processes "$NGPU" "$OPENR1/src/open_r1/gsm8k.py" \
        --config "$OPENR1/recipes/Qwen2.5-1.5B-Instruct/${M}_gsm8k/config.yaml" --vllm_mode colocate \
        --gradient_accumulation_steps "$GA" --output_dir "$RUN/$M/model" "${EXTRA[@]}" >"$RUN/$M/train.log" 2>&1
    local CODE=$?
    cd "$REPO" || return 1
    tail -5 "$RUN/$M/train.log"
    return $CODE
}

LIMIT=0
[[ $MODE == smoke ]] && LIMIT=32
EVAL_EXTRA=(--samples "${SAMPLES:-4}")
[[ -n ${EXTRA_STOP:-} ]] && EVAL_EXTRA+=(--extra-stop "$EXTRA_STOP")
evaluate() {  # evaluate LABEL MODEL GPU [more gsm8k_eval.py options]
    CUDA_VISIBLE_DEVICES=$3 python reinforcement_learning/gdpo/gsm8k_eval.py --model "$2" --label "$1" \
        --limit "$LIMIT" "${EVAL_EXTRA[@]}" "${@:4}" --out "$RUN/eval_$1.json" >"$RUN/eval_$1.log" 2>&1
    local CODE=$?
    tail -2 "$RUN/eval_$1.log"
    return $CODE
}

if [[ $MODE != eval ]]; then
    for M in $METHODS; do
        run "train_$M" train "$M"
    done
fi
# The evaluations are independent: one process per GPU, NGPU at a time
LABELS=(base) MODELS=(Qwen/Qwen2.5-1.5B-Instruct) FLAGS=("")
for M in $METHODS; do
    if [[ -f $MODELS_RUN/$M/model/config.json ]]; then LABELS+=("$M"); MODELS+=("$MODELS_RUN/$M/model"); FLAGS+=(""); fi
done
if [[ ${SEED_CHECK:-0} == 1 ]]; then
    LABELS+=(base_shared_seed); MODELS+=(Qwen/Qwen2.5-1.5B-Instruct); FLAGS+=(--shared-seed)
fi
PIDS=()
for I in "${!LABELS[@]}"; do
    # shellcheck disable=SC2086  # FLAGS[I] is empty or one word
    run "eval_${LABELS[I]}" evaluate "${LABELS[I]}" "${MODELS[I]}" $((I % NGPU)) ${FLAGS[I]} &
    PIDS+=($!)
    if (((I + 1) % NGPU == 0)); then
        for P in "${PIDS[@]}"; do wait "$P" || STATUS=1; done
        PIDS=()
    fi
done
for P in "${PIDS[@]}"; do wait "$P" || STATUS=1; done
run report pixi run --frozen -e pora python reinforcement_learning/gdpo/gsm8k_report.py --run "$RUN" --out "$OUT_DIR" \
    --fig "$FIG"
echo "[gdpo_gsm8k] exit code $STATUS; run folder $RUN; results in $OUT_DIR"
exit $STATUS
