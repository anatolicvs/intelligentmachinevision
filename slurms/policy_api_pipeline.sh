#!/bin/bash
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
# imv-gpu: default  # 4 GPUs with 141 GB each: the teacher needs 406 GB of weights in FP8 (tensor parallel 4)
#SBATCH --job-name=policy_api_pipeline
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Policy API project, the fine-tuning loop: teacher auto-labels, LoRA fine-tune of the student, predictions of
# every model on the test clips. Guide: integrations/policy_api/README.md. Submit from the repository root:
#
#   tools/submit.sh --test-only slurms/policy_api_pipeline.sh
#   tools/submit.sh --export=ALL,SMOKE=1 slurms/policy_api_pipeline.sh       # smoke run, about 30 min
#   tools/submit.sh slurms/policy_api_pipeline.sh
#
# Variables:
#   STAGES     default "pace teacher finetune predict evaluate". pace: decode at camera pace (CPU);
#              teacher: coordinate check and labels of all clips (GPUs 0-3, tensor parallel 4);
#              finetune: student LoRA seeds 0, 1, 2 on GPUs 0-2 and the Florence-2 LoRA on GPU 3;
#              predict: every model on the test clips, one GPU each; evaluate: metrics (CPU).
#   SEEDS      LoRA seeds of the student. Default "0 1 2".
#   EPOCHS     student epochs. Default 5.
#   SMOKE      1: 24 teacher clips, 1 epoch, 16 test clips. Default 0.
#   OUT        run folder. Default $POLICY_API_ROOT/runs/$SLURM_JOB_ID.
#   RESULTS    results file of evaluate. Default integrations/policy_api/results/quality.json (SMOKE: in OUT).
#   TENSORBOARD_ROOT  event files go to $TENSORBOARD_ROOT/policy_api/<run>_<job>. Default $IMV_DATA/tensorboard.
#   STAGE_DIRS node-local folders for a copy of the teacher weights, tried in order. Default "/tmp /dev/shm".
#              The first one with room for the weights plus 10 % gets the copy (16 parallel streams); vLLM then
#              loads from it, and the job deletes it after the teacher stage. "none": load from POLICY_API_ROOT.
#   GPU_MEM    gpu_memory_utilization of the vLLM engines (teacher and predictions). Default 0.95.
#   POLICY_API_MEM_FRACTION  PyTorch memory cap of each training process, a fraction of the GPU. Default: none.
#   The script also runs as a step of another job that has free GPU memory (srun --jobid=J --overlap ...
#   bash slurms/policy_api_pipeline.sh); then set POLICY_API_JOB to a name of its own, and GPU_MEM and
#   POLICY_API_MEM_FRACTION below the free share of each GPU.
#   Runtime and folders: integrations/policy_api/job_env.sh (POLICY_API_ROOT, RUNTIME, VLLM_IMAGE, OMP_THREADS).
#
# Needs: slurms/policy_api_fetch.sh (videos, models), slurms/policy_api_image.sh (image and overlay), and the
# frame data set (python -m integrations.policy_api.frames dataset; the pace stage builds it if it is missing).
# GPU use is logged every second to OUT/gpu.csv.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
cd "$REPO" || exit 1
source integrations/policy_api/job_env.sh
STAGES=${STAGES:-"pace teacher finetune predict evaluate"}
SEEDS=${SEEDS:-"0 1 2"}
EPOCHS=${EPOCHS:-5}
GPU_MEM=${GPU_MEM:-0.95}
SMOKE=${SMOKE:-0}
OUT=${OUT:-$ROOT/runs/$JOB}
FRAME_DIR=${POLICY_API_FRAME_DIR:-$ROOT/frames}
RESULTS=${RESULTS:-$REPO/integrations/policy_api/results/quality.json}
(( SMOKE )) && RESULTS=$OUT/quality.json
SOURCES_ARG=(); [[ -n ${SOURCES:-} ]] && SOURCES_ARG=(--sources "$SOURCES")
REF_ARG=(); [[ -n ${REFERENCE:-} ]] && REF_ARG=(--reference "$REFERENCE")
mkdir -p "$OUT/logs" || exit 1
check_runtime || exit 1
has() { [[ " $STAGES " == *" $1 "* ]]; }
step() { echo "[policy_api_pipeline] $(date +%H:%M:%S) $*"; }
LIM_T=(); LIM_P=(); EP=$EPOCHS
if (( SMOKE )); then LIM_T=(--every 20 --limit 24); LIM_P=(--limit 16); EP=1; fi

step "job $JOB node $(hostname) runtime $RUNTIME out $OUT stages: $STAGES"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpus.txt"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv,noheader,nounits -l 1 > "$OUT/gpu.csv" &
SMI=$!
STAGED=""
cleanup() { kill $SMI 2>/dev/null; [[ -n $STAGED ]] && rm -rf "$STAGED"; }
trap cleanup EXIT
trap 'exit 143' TERM INT

# Copy the teacher weights to a node-local folder: vLLM reads 94 shards one after the other, which is slow on a
# network file system. The copy runs 16 files at a time. OUT/stage.json records sizes and times.
stage_teacher() {
  local src=$ROOT/models/teacher need avail d t0 t1
  STAGE_DIRS=${STAGE_DIRS:-"/tmp /dev/shm"}
  df -Pk /tmp /dev/shm > "$OUT/df.txt" 2>&1
  [[ $STAGE_DIRS == none ]] && return 0
  need=$(du -sk "$src" | cut -f1)
  for d in $STAGE_DIRS; do
    avail=$(df -Pk "$d" 2>/dev/null | awk 'NR==2 {print $4}')
    [[ -n $avail ]] && (( avail > need * 11 / 10 )) || continue
    STAGED=$d/policy_api_teacher_$JOB
    mkdir -p "$STAGED" || { STAGED=""; continue; }
    t0=$(date +%s.%N)
    (cd "$src" && find . -type f -print0 | xargs -0 -P 16 -I{} cp --parents {} "$STAGED/") \
        || { rm -rf "$STAGED"; STAGED=""; continue; }
    t1=$(date +%s.%N)
    printf '{"dir": "%s", "kib": %s, "avail_kib": %s, "copy_s": %s}\n' "$d" "$need" "$avail" \
        "$(awk -v a="$t0" -v b="$t1" 'BEGIN {printf "%.1f", b - a}')" | tee "$OUT/stage.json"
    PY_ENV+=(POLICY_API_TEACHER_DIR="$STAGED")
    return 0
  done
  echo '{"dir": null}' | tee "$OUT/stage.json"
}

if has pace; then
  [[ -f $FRAME_DIR/frames.jsonl ]] || pyrun -m integrations.policy_api.frames dataset "${SOURCES_ARG[@]}" --out "$FRAME_DIR" || exit 1
  step "decode at camera pace"
  pyrun -m integrations.policy_api.frames pace "${SOURCES_ARG[@]}" --seconds 20 --out "$OUT/pace.json" > "$OUT/logs/pace.log" 2>&1 \
      || { tail -n 30 "$OUT/logs/pace.log"; exit 1; }
fi

if has teacher; then
  step "teacher: copy the weights to a node-local folder"
  stage_teacher
  step "teacher: coordinate check and labels (GPUs 0-3)"
  CUDA_VISIBLE_DEVICES=0,1,2,3 pyrun -m integrations.policy_api.label predict --model teacher --tp 4 \
      --gpu-memory-utilization "$GPU_MEM" --split all "${LIM_T[@]}" --coords-out "$OUT/coords_teacher.json" \
      --out "$OUT/teacher.jsonl" > "$OUT/logs/teacher.log" 2>&1 || { tail -n 40 "$OUT/logs/teacher.log"; exit 1; }
  grep -E '^\{' "$OUT/logs/teacher.log"
  [[ -n $STAGED ]] && rm -rf "$STAGED" && STAGED=""
fi

if has finetune; then
  step "fine-tune: student seeds $SEEDS on GPUs 0-2, Florence-2 LoRA on GPU 3"
  PIDS=(); g=0
  for s in $SEEDS; do
    CUDA_VISIBLE_DEVICES=$g pyrun -m integrations.policy_api.finetune --labels "$OUT/teacher.jsonl" --seed "$s" \
        --epochs "$EP" --out "$OUT/lora/seed$s" > "$OUT/logs/finetune_$s.log" 2>&1 &
    PIDS+=($!); g=$((g + 1))
  done
  CUDA_VISIBLE_DEVICES=3 pyrun -m integrations.policy_api.florence train --labels "$OUT/teacher.jsonl" \
      --out "$OUT/florence_lora" > "$OUT/logs/florence_train.log" 2>&1 &
  PIDS+=($!)
  ok=1; for p in "${PIDS[@]}"; do wait "$p" || ok=0; done
  grep -h -E '^\{' "$OUT"/logs/finetune_*.log "$OUT/logs/florence_train.log"
  (( ok )) || { tail -n 30 "$OUT"/logs/finetune_*.log "$OUT/logs/florence_train.log"; exit 1; }
fi

if has predict; then
  step "predictions on the test clips, one GPU each"
  set -- $SEEDS
  S0=$1; S1=${2:-$1}; S2=${3:-$1}
  P=(-m integrations.policy_api.label predict --split test --gpu-memory-utilization "$GPU_MEM" "${LIM_P[@]}")
  ( CUDA_VISIBLE_DEVICES=0 pyrun "${P[@]}" --model student --coords-out "$OUT/coords_student.json" \
        --out "$OUT/pred_student_base.jsonl" ) > "$OUT/logs/pred_gpu0.log" 2>&1 &
  A=$!
  ( export CUDA_VISIBLE_DEVICES=1
    pyrun "${P[@]}" --model student --adapter "$OUT/lora/seed$S0" --out "$OUT/pred_student_lora$S0.jsonl" &&
    pyrun "${P[@]}" --model student --adapter "$OUT/lora/seed$S0" --size 320 180 \
        --out "$OUT/pred_student_lora${S0}_320.jsonl" ) > "$OUT/logs/pred_gpu1.log" 2>&1 &
  B=$!
  ( export CUDA_VISIBLE_DEVICES=2
    for s in $(printf '%s\n' "$S1" "$S2" | sort -u); do
      [[ $s == "$S0" ]] && continue
      pyrun "${P[@]}" --model student --adapter "$OUT/lora/seed$s" --out "$OUT/pred_student_lora$s.jsonl" || exit 1
    done ) > "$OUT/logs/pred_gpu2.log" 2>&1 &
  C=$!
  ( export CUDA_VISIBLE_DEVICES=3
    pyrun -m integrations.policy_api.florence predict --split test "${LIM_P[@]}" --out "$OUT/pred_florence.jsonl" &&
    pyrun -m integrations.policy_api.florence predict --split test "${LIM_P[@]}" --adapter "$OUT/florence_lora" \
        --out "$OUT/pred_florence_lora.jsonl" ) > "$OUT/logs/pred_gpu3.log" 2>&1 &
  D=$!
  ok=1; for p in $A $B $C $D; do wait "$p" || ok=0; done
  grep -h -E '^\{' "$OUT"/logs/pred_gpu*.log
  (( ok )) || { tail -n 30 "$OUT"/logs/pred_gpu*.log; exit 1; }
fi

if has evaluate; then
  step "metrics against the reference labels and the teacher"
  pyrun -m integrations.policy_api.evaluate --run "$OUT" --out "$RESULTS" "${REF_ARG[@]}" || exit 1
fi
kill $SMI 2>/dev/null
pyrun -c "
import json, sys
from integrations.policy_api import analysis
print(json.dumps(analysis.gpu_window('$OUT/gpu.csv', 0, 4e9), indent=1))" > "$OUT/gpu_summary.json"
step "done: $OUT"
