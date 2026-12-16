#!/bin/bash
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
# imv-gpu: default  # one node; PER_GPU runs share each GPU, so the whole node works
#SBATCH --job-name=post_training
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The recipes of the Together Post-Training Cookbook on local GPUs (reinforcement_learning/post_training/README.md).
# Each run is one process of recipes.py with its own trainer and its own vLLM engine on one GPU.
# From the repository root:
#
#   bash reinforcement_learning/post_training/install_env.sh                          # one time, with internet
#   tools/submit.sh --test-only slurms/post_training.sh
#   tools/submit.sh --time=01:00:00 --export=ALL,STAGES=smoke slurms/post_training.sh
#   tools/submit.sh slurms/post_training.sh
#   tools/submit.sh --export=ALL,STAGES=temperature,SEEDS="0 1" slurms/post_training.sh
#   tools/submit.sh --export=ALL,STAGES=losses,GROUP=lr5e-5,GRPO_SET="learning_rate=5e-5 num_steps=40 validation_interval=10" slurms/post_training.sh
#   tools/submit.sh --export=ALL,STAGES="losses report" slurms/post_training.sh
#
# Stages, in this order: smoke (each recipe for a few steps), temperature (sampling temperature against the loss), probe (groups without a signal), losses (policy losses on GSM8K, with a fresh and with a stale generator), handoff (SFT, then
# GRPO, against GRPO alone), dpo, sft, tools (multi-turn, lockstep and async), mopd (three experts, one student), report.
#
# Settings (environment variables):
#   STAGES    Default "probe losses handoff dpo sft tools mopd report"
#   SEEDS     Default "0 1 2 3"
#   LOSSES    losses of the stale arm. Default "grpo gspo cispo dppo dro is" ("ppo" is "grpo" with another reduction)
#   FRESH_LOSSES  losses of the arm with fresh weights. Default "grpo is"
#   STALE     the stale arm publishes the weights to the generator every STALE steps. Default 10
#   TEMPERATURES, PENALTIES  sampling temperatures and penalty factors of the stage temperature. Default "0.7 1.0" and "1.0 0.0"
#   GRPO_SET  more config fields for the stage losses, for example "learning_rate=1e-4 num_steps=40"
#   MOPD_SET  more config fields of the experts in the stage mopd. The student takes the steps and the learning rate
#   PER_GPU   runs on one GPU at the same time. Default 2
#   RUN_LIMIT time after which a single run is stopped. Default 4h
#   GROUP     prefix of the run groups: $PT_ROOT/runs/GROUP_STAGE. Default main (smoke: smoke_JOBID)
#   PT_ROOT   Default $IMV_DATA/post_training: venv/, cookbook/, hf_home/, runs/
#   PT_CHECKPOINTS  training checkpoints of the runs. Default: a folder in /dev/shm that goes away with the job
# A run that has a summary.json already is skipped, so a second submit continues an interrupted job.
# nvidia-smi samples go to $PT_ROOT/runs/gpu_util_JOBID.csv every 30 s. TensorBoard files go to $TENSORBOARD_ROOT.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual$(date +%s)}
export PT_ROOT=${PT_ROOT:-$IMV_DATA/post_training} TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
PY=$PT_ROOT/venv/bin/python
STAGES=${STAGES:-probe losses handoff dpo sft tools mopd report}
SEEDS=${SEEDS:-0 1 2 3}
LOSSES=${LOSSES:-grpo gspo cispo dppo dro is}
FRESH_LOSSES=${FRESH_LOSSES:-grpo is}
STALE=${STALE:-10}
GRPO_SET=${GRPO_SET:-}
TEMPERATURES=${TEMPERATURES:-0.7 1.0}
PENALTIES=${PENALTIES:-1.0 0.0}
MOPD_SET=${MOPD_SET:-}
PER_GPU=${PER_GPU:-2}
RUN_LIMIT=${RUN_LIMIT:-4h}
GROUP=${GROUP:-main}
[[ -x $PY ]] || { echo "[pt] $PY is missing: run reinforcement_learning/post_training/install_env.sh" >&2; exit 2; }
export HF_HOME=$PT_ROOT/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 WANDB_MODE=disabled
export PYTORCH_ALLOC_CONF=expandable_segments:True USE_HUB_KERNELS=0
NGPU=$(nvidia-smi -L | wc -l)
CORES=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
export OMP_NUM_THREADS=$(( CORES / (NGPU * PER_GPU) > 8 ? 8 : CORES / (NGPU * PER_GPU) ))
mkdir -p "$PT_ROOT/runs" "$PT_ROOT/logs/$JOB" || exit 1

# The job reads its Python files during the run: use a copy, so that an edit in the repository changes nothing here.
CODE=$PT_ROOT/runs/code_$JOB
mkdir -p "$CODE" && cp reinforcement_learning/post_training/*.py "$CODE/" || exit 1
echo "[pt] job $JOB: $NGPU x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), $CORES cores, stages: $STAGES"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 >"$PT_ROOT/runs/gpu_util_$JOB.csv" &
MONITOR=$!
export PT_CHECKPOINTS=${PT_CHECKPOINTS:-/dev/shm/pt_checkpoints_$JOB}
mkdir -p "$PT_CHECKPOINTS" || exit 1
trap 'kill $MONITOR 2>/dev/null; [[ $PT_CHECKPOINTS == /dev/shm/* ]] && rm -rf "$PT_CHECKPOINTS"' EXIT

declare -a QUEUE=()
add() {  # add STAGE NAME ARGS...: one run of recipes.py, unless its summary exists
  local folder=$PT_ROOT/runs/${GROUP}_$1/$2 stage=$1 name=$2
  shift 2
  if [[ -f $folder/summary.json ]]; then echo "[pt] skip $stage/$name: done"; return; fi
  if [[ -d $folder ]]; then mv "$folder" "${folder}_stopped_$JOB"; fi
  QUEUE+=("$stage|$name|$*")
}

run_queue() {  # PER_GPU workers for each GPU take the runs in order. Returns the number of failed runs.
  local slots=$(( NGPU * ${1:-$PER_GPU} )) failed=0 i=0 slot pid
  declare -A owner=() label=()
  for entry in "${QUEUE[@]}"; do
    while (( ${#owner[@]} >= slots )); do wait_one; done
    for (( slot = 0; slot < slots; slot++ )); do
      [[ " ${owner[*]} " == *" $slot "* ]] || break
    done
    IFS='|' read -r stage name cmd <<<"$entry"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$(( slot % NGPU )) timeout -k 60 "$RUN_LIMIT" "$PY" "$CODE/recipes.py" $cmd --group "${GROUP}_$stage" --name "$name" \
      >"$PT_ROOT/logs/$JOB/${stage}_$name.log" 2>&1 &
    pid=$!
    owner[$pid]=$slot label[$pid]=$stage/$name
    echo "[pt] $(date +%H:%M:%S) start $stage/$name on GPU $(( slot % NGPU ))"
    (( ++i < slots )) && sleep 45       # vLLM measures the free GPU memory at its start: start the first runs one by one
  done
  while (( ${#owner[@]} > 0 )); do wait_one; done
  QUEUE=()
  return $failed
}

wait_one() {  # wait for any run, report it and free its slot
  local done_pid status=0
  wait -n -p done_pid "${!owner[@]}" || status=$?
  if (( status )); then
    failed=$(( failed + 1 ))
    echo "[pt] $(date +%H:%M:%S) FAILED ${label[$done_pid]} (status $status):"
    grep -v "^$" "$PT_ROOT/logs/$JOB/${label[$done_pid]/\//_}.log" | tail -5
  else
    echo "[pt] $(date +%H:%M:%S) ok ${label[$done_pid]}"
  fi
  unset "owner[$done_pid]"
}

flush() { if (( ${#QUEUE[@]} )); then run_queue || status=1; fi; }

status=0
for stage in $STAGES; do        # the stages only fill the queue: the runs of different stages share the GPUs
  echo "[pt] ===== $(date +%H:%M:%S) stage $stage"
  case $stage in
    smoke)
      [[ $GROUP == main ]] && GROUP=smoke_$JOB
      small="num_steps=4 validation_interval=2 num_val_examples=32"
      add smoke grpo grpo --eval-base --set $small
      add smoke cispo grpo --loss cispo --set $small model=Qwen/Qwen3.5-0.8B
      add smoke handoff sft_then_grpo --set $small
      add smoke dpo dpo --set max_steps=4 dataset_subsample=64 val_subsample=16 val_interval=2 training_checkpoint_interval=4
      add smoke sft sft --set max_steps=4 training_checkpoint_interval=4
      add smoke tools_sync tools --set num_steps=3 validation_interval=3
      add smoke tools_async tools --mode async --set num_steps=3 validation_interval=3
      add smoke mopd mopd --set num_steps=2 validation_interval=2 num_val_examples=16 ;;
    losses) # with fresh weights every loss has the same gradient: two losses check that. The stale arm separates them.
            for seed in $SEEDS; do
              for loss in $FRESH_LOSSES; do
                add losses "${loss}_n1_s$seed" grpo --loss "$loss" --seed "$seed" \
                    $([[ $loss == grpo ]] && echo --eval-base) ${GRPO_SET:+--set $GRPO_SET}
              done
              for loss in $LOSSES; do
                add losses "${loss}_n${STALE}_s$seed" grpo --loss "$loss" --seed "$seed" --sync-every "$STALE" \
                    ${GRPO_SET:+--set $GRPO_SET}
              done
            done ;;
    temperature) # the same GRPO run with two sampling temperatures, with and without the penalty on long answers
            for seed in $SEEDS; do for t in $TEMPERATURES; do for penalty in $PENALTIES; do
              add temperature "t${t}_p${penalty}_s$seed" grpo --seed "$seed" \
                  --set "temperature=$t" "overlong_penalty_factor=$penalty" ${GRPO_SET:-learning_rate=2e-5 num_steps=50 validation_interval=10}
            done; done; done ;;
    probe) add probe s0 probe ;;
    handoff) for seed in $SEEDS; do add handoff "s$seed" sft_then_grpo --seed "$seed"; done ;;
    dpo) for seed in $SEEDS; do add dpo "s$seed" dpo --seed "$seed"; done ;;
    sft) for seed in $SEEDS; do add sft "s$seed" sft --seed "$seed"; done ;;
    tools) for seed in $SEEDS; do for mode in sync async; do
             add tools "${mode}_s$seed" tools --mode "$mode" --seed "$seed"
           done; done ;;
    mopd) flush
          for seed in $SEEDS; do add mopd "s$seed" mopd --seed "$seed" --engine-memory 0.45 ${MOPD_SET:+--set $MOPD_SET}; done
          run_queue 1 || status=1 ;;          # four models in one process: one run for each GPU
    report) flush
            "$PY" "$REPO/reinforcement_learning/post_training/report.py" --group "$GROUP" || status=1 ;;
    *) echo "[pt] unknown stage $stage" >&2; status=2 ;;
  esac
done
flush
echo "[pt] ===== $(date +%H:%M:%S) end, status $status"
exit $status
