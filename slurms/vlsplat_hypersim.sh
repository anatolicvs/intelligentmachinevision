#!/bin/bash
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
# imv-gpu: default  # GPUs with compute capability 8.0, 8.6, 8.9 or 9.0 (the build targets of the extensions)
#SBATCH --job-name=vlsplat_hypersim
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Run VLSplat (third_party/VLSplat, unchanged) on the open Hypersim scene ai_048_010. Lesson and results:
# integrations/vlsplat/README.md. The job uses the whole node: one task per GPU at the same time.
# Submit from the repository root:
#
#   tools/submit.sh --export=ALL,TASKS=masks+smoke --time=0-03:00:00 slurms/vlsplat_hypersim.sh
#   tools/submit.sh --export=ALL,TASKS="render@0 render@1 render@2 point+point_baseline@0 point+point_baseline@1 point+point_baseline@2" slurms/vlsplat_hypersim.sh
#
# TASKS is a list of tasks. A task is STAGE[+STAGE...][@SEED]: its stages run one after the other on one GPU.
# Use "+", not ",": sbatch --export splits its value at commas.
# Task k runs on GPU k mod (number of GPUs); tasks on the same GPU run one after the other. Each task writes to
# its own folder $RUN/<task stages>_s<SEED> and uses its own GUI port, so tasks do not share files.
#
# Stages (integrations/vlsplat/pipeline.py): masks (step 0, open stand-in for SAM3), smoke (short render run),
# render (render protocol + Unified-Lift baseline), point (point protocol), point_baseline (Unified-Lift on the
# point protocol from the step-1 checkpoint of the point stage of the same task; a task without a point stage
# reads REUSE_RUN). render and point need the masks of an earlier job. masks and smoke use one GPU: masks
# must finish before the other stages, and the two take about 10 min.
#
# Variables:
#   TASKS    the tasks. Default: masks+smoke
#   VLSPLAT  data folder. Default $IMV_DATA/vlsplat
#   SCENE    Hypersim scene. Default ai_048_010
#   SEED     seed of a task without @SEED (safe_state of the upstream training). Default 0
#   RUN      output folder. Default $VLSPLAT/runs/<job id>
#   REUSE_RUN  a point run folder for a point_baseline task without a point stage
# Outputs: $RUN/<task>/results_<stage>.json, $RUN/<task>/logs/<step>.log, $RUN/<task>/output/ (checkpoints),
# $RUN/<task>/eval_*/ (label maps), $RUN/gpu_util.csv (nvidia-smi every 30 s) and $RUN/gpu_util_mean.txt.
#
# Install once, on a login node (it needs the network), from the repository root:
#   bash integrations/vlsplat/install.sh
# It builds both uv environments from the frozen uv.lock files, the two CUDA extensions with nvcc 12.1 from pixi,
# fetches the pinned weights (sha256 checked) and converts the scene. The job then runs offline.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"

V=${VLSPLAT:-$IMV_DATA/vlsplat}
SCENE=${SCENE:-ai_048_010}
TASKS=${TASKS:-masks+smoke}
RUN=${RUN:-$V/runs/${SLURM_JOB_ID:-local}}
mkdir -p "$RUN"
export HF_HOME=$V/hf_home HF_HUB_OFFLINE=1 TORCH_HOME=$V/torch_home PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH=$REPO

# The GPUs of the node: the list in CUDA_VISIBLE_DEVICES, or all GPUs that nvidia-smi shows.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
NGPU=${#GPUS[@]}
THREADS=$(( $(nproc) / NGPU ))
echo "GPUs: ${GPUS[*]}; $(nproc) cores, $THREADS threads per task"
nvidia-smi --query-gpu=name,memory.total,driver_version,index --format=csv,noheader | tee "$RUN/gpu.txt"
git -C third_party/VLSplat rev-parse HEAD > "$RUN/upstream_commit.txt"

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 \
  > "$RUN/gpu_util.csv" &
SAMPLER=$!

run_task() {  # GPU, slot number, task
  local gpu=$1 slot=$2 task=$3 seed=${SEED:-0} stages out reuse c start code=0
  stages=${task%@*}
  [[ $task == *@* ]] && seed=${task##*@}
  out="$RUN/${stages}_s$seed"
  reuse=${REUSE_RUN:-}
  [[ "+$stages+" == *"+point+"* ]] && reuse=$out
  mkdir -p "$out"
  cp "$RUN/upstream_commit.txt" "$out/"
  for stage in ${stages//+/ }; do
    start=$(date +%s)
    CUDA_VISIBLE_DEVICES=$gpu PORT=$((6009 + slot)) OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
      OPENBLAS_NUM_THREADS=$THREADS "$V/venv/bin/python" -m integrations.vlsplat.pipeline "$stage" \
      --src "$V/src" --data "$V/data/hypersim" --scene "$SCENE" --run "$out" --py "$V/venv/bin/python" \
      --py-masks "$V/venv_masks/bin/python" --weights "$V/weights" --sam2-src "$V/sam2_src" --seed "$seed" \
      --reuse-run "$reuse" >> "$out/pipeline.log" 2>&1
    c=$?
    echo "== task $task, stage $stage, GPU $gpu: exit $c after $(($(date +%s) - start)) s"
    if ((c != 0)); then code=$c; fi
  done
  return $code
}

run_slot() {  # slot number: the tasks k with k mod NGPU = slot, one after the other
  local slot=$1 k code=0
  for ((k = slot; k < ${#TASK_LIST[@]}; k += NGPU)); do
    run_task "${GPUS[$slot]}" "$slot" "${TASK_LIST[$k]}" || code=$?
  done
  return $code
}

read -r -a TASK_LIST <<< "$TASKS"
start=$(date +%s)
pids=()
for ((slot = 0; slot < NGPU && slot < ${#TASK_LIST[@]}; slot++)); do
  run_slot "$slot" &
  pids+=($!)
done
code=0
for pid in "${pids[@]}"; do wait "$pid" || code=$?; done
kill "$SAMPLER" 2>/dev/null
echo "== all tasks: exit $code after $(($(date +%s) - start)) s"
awk -F', *' '{n[$2]++; u[$2]+=$3; m[$2]+=$4} END {for (g in n) printf "GPU %s: mean utilization %.1f %%, mean memory %.0f MiB, %d samples\n", g, u[g]/n[g], m[g]/n[g], n[g]}' \
  "$RUN/gpu_util.csv" | sort | tee "$RUN/gpu_util_mean.txt"
exit $code
