#!/bin/bash
#SBATCH --time=1-12:00:00
#SBATCH --nodes=1
# imv-gpu: 80gb  # full fine-tuning needs more than 70 GB on one GPU (openpi README); the job uses all GPUs of the node
#SBATCH --job-name=openpi_finetune
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Fine-tune one model of openpi on the LIBERO demonstrations and measure its success in the simulator
# (integrations/openpi/README.md, "Three models, one task"). One job is one model. From the repository root:
#
#   tools/submit.sh --export=ALL,CONFIG=pi0_libero slurms/openpi_finetune.sh
#   tools/submit.sh --export=ALL,CONFIG=pi0_fast_libero slurms/openpi_finetune.sh
#   tools/submit.sh --export=ALL,CONFIG=pi05_libero slurms/openpi_finetune.sh
#   tools/submit.sh --time=01:00:00 --export=ALL,CONFIG=pi0_libero,STEPS=200,EXP=pilot,TRIALS=1 slurms/openpi_finetune.sh
#
# Stages: stats (normalization statistics, CPU), train (the upstream scripts/train.py with the upstream config, data
# parallel on all GPUs), eval (the four LIBERO suites, SHARDS servers and clients for each suite), official (the same evaluation of the checkpoint
# that Physical Intelligence published), report (integrations/openpi/finetune_report.py).
#
# Install one time: the blocks in slurms/vla_libero_eval.sh and slurms/vla_libero_train_check.sh, then
#   for c in pi0_base pi0_fast_base pi05_base; do
#     pixi run --frozen python -I vla/tools/openpi_fetch_checkpoint.py $c; done
# The stage official downloads the published checkpoint to SCRATCH, so the compute node needs internet for it.
#
# Settings (environment variables):
#   CONFIG   pi0_libero (default), pi0_fast_libero or pi05_libero
#   STAGES   Default "stats train eval official report"
#   STEPS    Default: the value of the config, 30000
#   BATCH    global batch size. Default: the value of the config (32, 32 and 256)
#   EXP      name of the run. Default full
#   WORKERS  data loader processes. Default 32
#   TRIALS   trials for each of the 40 tasks. Default 50: 2,000 trials for each checkpoint
#   SHARDS   policy servers for each suite: 1, 2 or 5 (default). Each one takes its part of the ten tasks
#   DELTA    on or off: the extra delta transform of the LIBERO actions. Default: the value of the config. The LIBERO
#            actions are pose changes already, so "on" subtracts the pose a second time (openpi issue 1047).
#            "off" trains pi0_fast_libero with the statistics of pi05_libero: same data, same chunk length, no transform
#   SEED     seed of the simulator. Default 7 (openpi examples/libero/main.py)
#   SCRATCH  folder for the training state and the Arrow copy of the data (33 GB). Default /dev/shm: one state of pi0 has
#            about 60 GB, and a node has 1.5 TB of memory. The job keeps only the final weights, in bfloat16 (about 6 GB), below
#            $OPENPI_ROOT/finetune/CONFIG/EXP/checkpoint. The policy server of openpi loads bfloat16 anyway.
#   OPENPI_ROOT  Default $IMV_DATA/openpi
# The training state goes away with the job, so a training must end inside one job.
# The published pi0_fast_libero runs with z-score normalization, as openpi trained it (openpi issue 849).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
OPENPI_ROOT=${OPENPI_ROOT:-$IMV_DATA/openpi}
CONFIG=${CONFIG:-pi0_libero}
STAGES=${STAGES:-stats train eval official report}
EXP=${EXP:-full}
WORKERS=${WORKERS:-32}
TRIALS=${TRIALS:-50}
SEED=${SEED:-7}
SHARDS=${SHARDS:-5}
DELTA=${DELTA:-config}
PY=$OPENPI_ROOT/venv/bin/python
JOB=${SLURM_JOB_ID:-local}
TRAIN=$OPENPI_ROOT/train
RUN=$OPENPI_ROOT/finetune/$CONFIG/$EXP
DATASET=physical-intelligence/libero
NGPU=$(nvidia-smi -L | wc -l)
case $CONFIG in
  pi0_libero) BASE=pi0_base ;;
  pi0_fast_libero) BASE=pi0_fast_base ;;
  pi05_libero) BASE=pi05_base ;;
  *) echo "[finetune] unknown CONFIG $CONFIG" >&2; exit 2 ;;
esac
STATS=$CONFIG TRAIN_ARGS=() OFFICIAL_ARGS=""
[[ $CONFIG == pi0_fast_libero ]] && OFFICIAL_ARGS="--norm zscore"
case $DELTA in
  config) ;;
  on) TRAIN_ARGS=(--data.extra-delta-transform) ;;
  off) TRAIN_ARGS=(--data.no-extra-delta-transform)
       case $CONFIG in
         pi0_fast_libero) STATS=pi05_libero; TRAIN_ARGS+=(--data.assets.assets-dir "$TRAIN/assets/pi05_libero") ;;
         pi05_libero) ;;
         *) echo "[finetune] DELTA=off needs statistics without the transform for $CONFIG" >&2; exit 2 ;;
       esac ;;
  *) echo "[finetune] unknown DELTA $DELTA" >&2; exit 2 ;;
esac
SCRATCH=${SCRATCH:-/dev/shm}/openpi_$JOB
mkdir -p "$RUN" "$TRAIN/logs" "$TRAIN/home" "$OPENPI_ROOT/cache" "$SCRATCH" || exit 1
export OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data HF_HOME=$OPENPI_ROOT/hf_home
export HF_LEROBOT_HOME=$OPENPI_ROOT/hf_home/lerobot XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export HF_DATASETS_CACHE=$SCRATCH/datasets        # the first load writes an Arrow copy of 33 GB: keep it on the node
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
echo "[finetune] job $JOB: $CONFIG ($BASE), experiment $EXP, $NGPU x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 >"$RUN/gpu_util_$JOB.csv" &
MONITOR=$!
trap 'kill $MONITOR 2>/dev/null; rm -rf "$SCRATCH"' EXIT
status=0

stamp() { while IFS= read -r line; do printf '%s %s\n' "$(date +%s.%N)" "$line"; done; }

stage_stats() {       # openpi needs the quantiles and moments of state and actions before a training run
  local file=$TRAIN/assets/$STATS/$DATASET/norm_stats.json
  if [[ ! -f $file ]]; then
    (cd "$TRAIN" && HOME=$TRAIN/home JAX_PLATFORMS=cpu "$PY" "$OPENPI_ROOT/repo/scripts/compute_norm_stats.py" \
        --config-name "$STATS" >"$RUN/norm_stats_$JOB.log" 2>&1) || { tail -5 "$RUN/norm_stats_$JOB.log"; return 1; }
  fi
  cp "$file" "$RUN/norm_stats.json"
}

stage_train() {
  local last code
  (cd "$TRAIN" && HOME=$TRAIN/home XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 "$PY" "$OPENPI_ROOT/repo/scripts/train.py" "$CONFIG" \
      --exp-name "$EXP" --overwrite --checkpoint-base-dir "$SCRATCH/checkpoints" --no-wandb-enabled \
      --num-workers "$WORKERS" --log-interval 50 --save-interval 10000 --keep-period 10000 \
      ${STEPS:+--num-train-steps $STEPS} ${BATCH:+--batch-size $BATCH} "${TRAIN_ARGS[@]}" \
      --weight-loader.params-path "$OPENPI_ROOT/checkpoints/$BASE/params" 2>&1) | stamp >>"$RUN/train.log"
  code=${PIPESTATUS[0]}
  grep -E "Step [0-9]+: " "$RUN/train.log" | cut -d' ' -f2- | sed -n '1p;$p'
  (( code == 0 )) || { tail -15 "$RUN/train.log" | cut -c1-300; return 1; }
  last=$(find "$SCRATCH/checkpoints/$CONFIG/$EXP" -mindepth 1 -maxdepth 1 -type d -regex '.*/[0-9]+' | sort -V | tail -1)
  du -sh "$last"/* | sed 's/^/[finetune] /'
  if [[ $EXP != pilot* ]]; then         # params and assets are all that a policy needs
    JAX_PLATFORMS=cpu "$PY" integrations/openpi/export_params.py "$last" "$SCRATCH/export" || return 1
    rm -rf "$RUN/checkpoint" && cp -r "$SCRATCH/export" "$RUN/checkpoint" || return 1
  fi
}

evaluate() {  # evaluate LABEL CHECKPOINT SERVER_ARGS: the four suites at the same time, SHARDS servers and clients for each
  local out=$RUN/eval_$1 suites=(libero_spatial libero_object libero_goal libero_10) pids=() i k part=$(( 10 / SHARDS )) code=0
  mkdir -p "$out"
  echo "[finetune] $(date +%H:%M:%S) eval $1: $2 ${3:-}"
  for i in "${!suites[@]}"; do
    if [[ $(cat "$out"/episodes_"${suites[$i]}"_*.jsonl 2>/dev/null | wc -l) -ge $(( 10 * TRIALS )) ]]; then continue; fi
    for (( k = 0; k < SHARDS; k++ )); do
      # A shard of an earlier job counts when it has all its episodes and no write error of the file system (a full
      # disk is no failure of the policy). Else its files move to partial/ and the shard runs again from its first task.
      local files=("$out"/episodes_"${suites[$i]}"_*_"$1"_"$i$k".jsonl)
      if [[ -e ${files[0]} ]]; then
        if [[ $(cat "${files[@]}" | grep -v -c "Disk quota exceeded") -ge $(( part * TRIALS )) ]] \
           && ! grep -q "Disk quota exceeded" "${files[@]}"; then continue; fi
        mkdir -p "$out/partial" && mv "${files[@]}" "$out/partial/"
      fi
      CUDA_VISIBLE_DEVICES=$(( i % NGPU )) MUJOCO_EGL_DEVICE_ID=$(( i % NGPU )) SLURM_JOB_ID=${JOB}_${1}_$i$k SUITE=${suites[$i]} \
        TASK_IDS=$(( k * part ))-$(( k * part + part - 1 )) TRIALS=$TRIALS SEED=$SEED OUT_DIR=$out CONFIG=$CONFIG \
        CHECKPOINT=$2 SERVER_ARGS=${3:-} VIDEOS=none bash slurms/vla_libero_eval.sh >"$out/${suites[$i]}_${k}_$JOB.log" 2>&1 &
      pids+=($!)
    done
    sleep 20          # the servers of one suite read 6 to 12 GB each: start the suites one after the other
  done
  for i in "${pids[@]}"; do wait "$i" || code=1; done
  cat "$out"/episodes_*.jsonl | "$PY" -c "
import json, sys
rows = [json.loads(line) for line in sys.stdin]
print('[finetune] eval $1:', sum(r['success'] for r in rows), 'of', len(rows), 'trials succeed')"
  return $code
}

for stage in $STAGES; do
  echo "[finetune] ===== $(date +%H:%M:%S) $stage"
  case $stage in
    stats) stage_stats || { echo "[finetune] FAILED stats"; exit 1; } ;;
    train) stage_train || { echo "[finetune] FAILED train"; exit 1; } ;;
    eval) last=$(find "$SCRATCH/checkpoints/$CONFIG/$EXP" -mindepth 1 -maxdepth 1 -type d -regex '.*/[0-9]+' 2>/dev/null | sort -V | tail -1)
          evaluate ours "${last:-$RUN/checkpoint}" "$([[ $DELTA == config ]] || echo "--extra-delta $DELTA")" || { echo "[finetune] FAILED eval"; status=1; } ;;
    official)
      published=$OPENPI_ROOT/checkpoints/$CONFIG
      if [[ ! -f $published/_fetch_manifest.json ]]; then
        published=$SCRATCH/$CONFIG
        pixi run --frozen python -I vla/tools/openpi_fetch_checkpoint.py "$CONFIG" --root "$SCRATCH" | tail -1 || status=1
      fi
      evaluate official "$published" "$OFFICIAL_ARGS" || { echo "[finetune] FAILED official"; status=1; } ;;
    report) pixi run --frozen python integrations/openpi/finetune_report.py --root "$OPENPI_ROOT/finetune" --config "$CONFIG" --exp "$EXP" || status=1 ;;
    *) echo "[finetune] unknown stage $stage" >&2; status=2 ;;
  esac
done
echo "[finetune] ===== $(date +%H:%M:%S) end, status $status"
exit $status
