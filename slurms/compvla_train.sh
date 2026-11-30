#!/bin/bash
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
# imv-gpu: 80gb  # 80 GB of GPU memory (A100 80GB, H100, H200): full fine-tuning does not fit 32 GB
#SBATCH --job-name=compvla_train
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# CompVLA: train the official model with the official script, one model for each task, on one GPU for each model.
# The defaults are the settings of the paper (App. A.1) and of third_party/CompVLA/configs/config_compvla.yaml:
# 100,000 steps, batch size 32, bfloat16, all three model parts trainable, start weights lerobot/pi0_base.
# Guide: integrations/compvla/README.md. Digest: third_party/_digests/compvla.md.
# Submit from the repository root:
#
#   tools/submit.sh slurms/compvla_train.sh                               # 4 tasks, 100,000 steps each
#   tools/submit.sh --export=ALL,TASKS=Erase slurms/compvla_train.sh      # one task
#   tools/submit.sh --time=0-02:00:00 --export=ALL,RUN=smoke,TASKS=Dispense,STEPS=300,SAVE_FREQ=300 \
#       slurms/compvla_train.sh                                           # path check, no trained model
#
# A node with 4 GPUs trains the 4 tasks at the same time, one GPU for each task. A node with 1 GPU trains them one
# after the other. With fewer tasks than GPUs, each task takes an equal group of GPUs (accelerate, one process for
# each GPU). The batch of one optimizer step stays BATCH: each process takes BATCH / GPUS_PER_TASK samples.
# Submit the same command again after a time limit or a failure: each task continues from its last checkpoint.
#
# Variables:
#   TASKS         default "Erase Pivot PnP Dispense"
#   RUN           name of the run. Default full. Output: $COMPVLA_HOME/train_results/$RUN/<Task>/
#   STEPS         training steps. Default 100000
#   BATCH         batch size. Default 32
#   SAVE_FREQ     steps between checkpoints. Default 10000
#   LOG_FREQ      steps between log lines. Default 10
#   WORKERS       data loader processes for each training process. Default 8
#   GPUS_PER_TASK GPUs of one task. Default auto: the GPUs of the node divided by the number of tasks, at least 1.
#                 A run must continue with the value of its first job: the checkpoint stores the batch of one process.
#   THREADS       CPU threads of each training process (OMP_NUM_THREADS, MKL_NUM_THREADS). Default 8
#   SEED          default 1000 (the LeRobot default)
#   TRAIN_PARTS   trainable flags for [VLM, Action Expert, Compliance Expert]. Default "[true, true, true]"
#   KEEP_STATES   last (default): remove the optimizer state of each checkpoint before the last one.
#                 all: keep each state. One state is about twice the size of the model weights.
#   EVAL          1 (default): after the training of a task, run the open-loop test on the held-out episodes
#                 for each checkpoint (integrations/compvla/open_loop_eval.py). 0: no test.
#   EXTRA_ARGS    more options for train.py, added last
#   COMPVLA_HOME  default $IMV_DATA/compvla
# Outputs:
#   $COMPVLA_HOME/train_results/$RUN/<Task>/checkpoints/<step>/pretrained_model/   model weights and processors
#   $COMPVLA_HOME/train_results/$RUN/logs/<Task>_<job>.log                         train.py output, a time on each line
#   $COMPVLA_HOME/train_results/$RUN/logs/gpu_<job>.csv                            GPU memory and load, every 30 s
#   $COMPVLA_HOME/train_results/$RUN/logs/<Task>_<job>.gpu                         GPU indices of the task, with commas
#   integrations/compvla/results/train_<RUN>_<Task>.json                           loss, speed, memory (train_report.py)
#   integrations/compvla/results/open_loop_<RUN>_<Task>.json                       held-out errors (open_loop_eval.py)
#
# Install one time on a node with internet, from the repository root:
#   bash integrations/compvla/install_env.sh             # venv
#   bash integrations/compvla/install_env.sh fetch       # start weights, 14.0 GB
#   HF_TOKEN=... bash integrations/compvla/install_env.sh tokenizer   # gated PaliGemma tokenizer
#   tools/submit.sh slurms/compvla_convert.sh            # data sets
# The job makes no request to the Hugging Face hub: everything is on disk.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
COMPVLA_HOME=${COMPVLA_HOME:-$IMV_DATA/compvla}
SRC=$REPO/third_party/CompVLA
PY=$COMPVLA_HOME/venv/bin/python
TASKS=${TASKS:-Erase Pivot PnP Dispense}
RUN=${RUN:-full}
STEPS=${STEPS:-100000}
BATCH=${BATCH:-32}
SAVE_FREQ=${SAVE_FREQ:-10000}
LOG_FREQ=${LOG_FREQ:-10}
WORKERS=${WORKERS:-8}
GPUS_PER_TASK=${GPUS_PER_TASK:-auto}  # auto: share the GPUs of the node evenly among the tasks (DDP inside a task)
THREADS=${THREADS:-8}                # CPU threads of each training process (OMP and MKL); loader workers come on top
SEED=${SEED:-1000}
TRAIN_PARTS=${TRAIN_PARTS:-[true, true, true]}
KEEP_STATES=${KEEP_STATES:-last}
EVAL=${EVAL:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}
JOB=${SLURM_JOB_ID:-local}
OUT_ROOT=$COMPVLA_HOME/train_results/$RUN
LOGS=$OUT_ROOT/logs
PI0=$COMPVLA_HOME/checkpoints/pi0
TOKENIZER=google/paligemma-3b-pt-224

export HF_HOME=$COMPVLA_HOME/hf_home
export HF_LEROBOT_HOME=$COMPVLA_HOME/hf_home/lerobot
export HF_HUB_OFFLINE=1               # no request to the hub from a job
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled            # no run data leaves the cluster
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS   # unset, each process starts a thread for every core
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_compvla
export PYTHONPATH=$SRC${PYTHONPATH:+:$PYTHONPATH}   # train.py imports models.compvla and utils.Lie

mkdir -p "$LOGS"
echo "[compvla_train] host $(hostname), job $JOB, run $RUN, tasks: $TASKS, $STEPS steps, batch $BATCH"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
read -r -a TASK_LIST <<< "$TASKS"
if [[ $GPUS_PER_TASK == auto ]]; then
    GPUS_PER_TASK=$(( ${#GPUS[@]} / ${#TASK_LIST[@]} ))
    (( GPUS_PER_TASK < 1 )) && GPUS_PER_TASK=1
fi
if (( BATCH % GPUS_PER_TASK != 0 )); then
    echo "[compvla_train] BATCH=$BATCH is not a multiple of GPUS_PER_TASK=$GPUS_PER_TASK"; exit 1
fi
# train.py reports "effective batch = batch_size x processes": the batch of each process shrinks, so the batch
# of one optimizer step stays BATCH (32 in the paper) for any number of GPUs.
PER_GPU_BATCH=$(( BATCH / GPUS_PER_TASK ))
GROUPS_OF_GPUS=()
for (( i = 0; i + GPUS_PER_TASK <= ${#GPUS[@]}; i += GPUS_PER_TASK )); do
    GROUPS_OF_GPUS+=("$(IFS=,; echo "${GPUS[*]:i:GPUS_PER_TASK}")")
done
echo "[compvla_train] ${#TASK_LIST[@]} tasks, $GPUS_PER_TASK GPU(s) each, batch $PER_GPU_BATCH per GPU, $BATCH per step, GPU groups: ${GROUPS_OF_GPUS[*]}"
if (( ${#GPUS[@]} == 0 )); then echo "[compvla_train] no GPU"; exit 1; fi

# 1. Everything must be on disk before a GPU hour is spent.
MISSING=0
need() { if [[ ! -e $1 ]]; then echo "[compvla_train] missing: $1 ($2)"; MISSING=1; fi; }
need "$PY" "bash integrations/compvla/install_env.sh"
need "$PI0/model.safetensors" "bash integrations/compvla/install_env.sh fetch"
for TASK in $TASKS; do
    need "$COMPVLA_HOME/datasets/lerobot/$TASK/.converted" "tools/submit.sh slurms/compvla_convert.sh"
done
if [[ $MISSING == 0 ]] && ! "$PY" -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('$TOKENIZER')" 2>/dev/null; then
    echo "[compvla_train] missing: the tokenizer $TOKENIZER in $HF_HOME (bash integrations/compvla/install_env.sh tokenizer)"
    MISSING=1
fi
if [[ $MISSING == 1 ]]; then exit 1; fi

stamp() { while IFS= read -r LINE; do printf '%s %s\n' "$(date +%s.%N)" "$LINE"; done; }

# GPU log: seconds since start, GPU index, MiB in use, load in percent.
T0=$(date +%s)
(
    while true; do
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
            | sed "s/^/$(( $(date +%s) - T0 )), /"
        sleep 30
    done
) > "$LOGS/gpu_$JOB.csv" 2>/dev/null &
GPU_LOGGER=$!

# Remove the optimizer state of each checkpoint before the last one. LeRobot moves the link "last" after a save.
prune_states() {   # prune_states TASK_DIR
    local last step dir
    [[ $KEEP_STATES == last && -L $1/checkpoints/last ]] || return 0
    last=$(basename "$(readlink -f "$1/checkpoints/last")")
    for dir in "$1"/checkpoints/[0-9]*/; do
        step=$(basename "$dir")
        if (( 10#$step < 10#$last )) && [[ -d $dir/training_state ]]; then rm -rf "${dir:?}training_state"; fi
    done
}

run_task() {   # run_task TASK GPU_LIST PORT
    local task=$1 gpu=$2 port=$3 out=$OUT_ROOT/$1 log=$LOGS/$1_$JOB.log rc
    local final
    final=$out/checkpoints/$(printf '%06d' "$STEPS")/pretrained_model/model.safetensors
    local nproc=$(( $(tr -cd , <<< "$gpu" | wc -c) + 1 ))
    export CUDA_VISIBLE_DEVICES=$gpu
    echo "$gpu" > "$LOGS/${task}_$JOB.gpu"
    cd "$OUT_ROOT" || return 1
    if [[ -f $final ]]; then
        echo "[compvla_train] $task: the checkpoint of step $STEPS exists, no training"
        rc=0
    else
        if [[ -f $out/checkpoints/last/pretrained_model/train_config.json ]]; then
            # A resumed run takes its batch size from the checkpoint. The batch of one step must stay BATCH.
            local saved
            saved=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['batch_size'])" \
                "$out/checkpoints/last/pretrained_model/train_config.json")
            if (( saved * nproc != BATCH )); then
                echo "[compvla_train] $task: the checkpoint has batch $saved for each process. $nproc process(es) give" \
                    "$(( saved * nproc )) for each step, not $BATCH. Submit again with GPUS_PER_TASK=$(( BATCH / saved ))."
                return 1
            fi
            echo "[compvla_train] $task on GPU $gpu: continue from $(basename "$(readlink -f "$out/checkpoints/last")")"
            set -- --resume=true --config_path="$out/checkpoints/last/pretrained_model/train_config.json"
        else
            # A folder without a checkpoint is a run that stopped before its first save. LeRobot refuses such a folder.
            if [[ -d $out ]]; then rm -rf "${out:?}"; fi
            echo "[compvla_train] $task on GPU $gpu: start from $PI0"
            # shellcheck disable=SC2086
            set -- --config_path="$SRC/configs/config_compvla.yaml" \
                --dataset.repo_id="$task" --dataset.root="$COMPVLA_HOME/datasets/lerobot/$task" \
                --dataset.video_backend=pyav \
                --policy.pretrained_path="$PI0" --policy.train_model_list="$TRAIN_PARTS" \
                --policy.use_joint_in_training=true --policy.use_compliance_expert=true \
                --steps="$STEPS" --batch_size="$PER_GPU_BATCH" --save_freq="$SAVE_FREQ" --log_freq="$LOG_FREQ" \
                --num_workers="$WORKERS" --seed="$SEED" --wandb.enable=false \
                --output_dir="$out" --job_name="compvla_${RUN}_$task" $EXTRA_ARGS
        fi
        ( while sleep 300; do prune_states "$out"; done ) > /dev/null 2>&1 &
        local pruner=$!
        if (( nproc > 1 )); then
            "$PY" -m accelerate.commands.launch --multi_gpu --num_machines=1 --num_processes="$nproc" \
                --main_process_port="$port" --mixed_precision=no --dynamo_backend=no \
                "$SRC/train.py" "$@" 2>&1 | stamp >> "$log"
        else
            "$PY" "$SRC/train.py" "$@" 2>&1 | stamp >> "$log"
        fi
        rc=${PIPESTATUS[0]}
        pkill -P "$pruner" 2>/dev/null
        kill "$pruner" 2>/dev/null
        prune_states "$out"
        echo "[compvla_train] $task: train.py exit code $rc, log $log"
    fi
    cd "$REPO" || return 1
    LOG_FREQ=$LOG_FREQ SAVE_FREQ=$SAVE_FREQ "$PY" integrations/compvla/train_report.py --run "$RUN" --task "$task" || true
    if [[ $rc == 0 && $EVAL == 1 ]]; then
        "$PY" integrations/compvla/open_loop_eval.py --run "$RUN" --task "$task" 2>&1 | stamp >> "$LOGS/eval_${task}_$JOB.log"
        rc=${PIPESTATUS[0]}
        echo "[compvla_train] $task: open-loop test exit code $rc, log $LOGS/eval_${task}_$JOB.log"
    fi
    return "$rc"
}

# 2. One task for each GPU. A task that waits takes the first GPU that becomes free.
declare -A GPU_OF TASK_OF
FREE=("${GROUPS_OF_GPUS[@]}")
PORT=29500
STATUS=0
for TASK in $TASKS; do
    while (( ${#FREE[@]} == 0 )); do
        wait -n -p DONE "${!GPU_OF[@]}" || { STATUS=1; echo "[compvla_train] ${TASK_OF[$DONE]}: failed"; }
        FREE+=("${GPU_OF[$DONE]}")
        unset "GPU_OF[$DONE]"
    done
    GPU=${FREE[0]}
    FREE=("${FREE[@]:1}")
    PORT=$(( PORT + 1 ))
    run_task "$TASK" "$GPU" "$PORT" &
    GPU_OF[$!]=$GPU
    TASK_OF[$!]=$TASK
done
while (( ${#GPU_OF[@]} > 0 )); do
    wait -n -p DONE "${!GPU_OF[@]}" || { STATUS=1; echo "[compvla_train] ${TASK_OF[$DONE]}: failed"; }
    unset "GPU_OF[$DONE]"
done
pkill -P "$GPU_LOGGER" 2>/dev/null
kill "$GPU_LOGGER" 2>/dev/null
echo "[compvla_train] done, status $STATUS, $(( $(date +%s) - T0 )) s"
exit $STATUS
