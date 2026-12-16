#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
# imv-gpu: default  # 4 GPUs: 4 fine-tuning runs on each, then the predictions of the chosen adapters
#SBATCH --job-name=policy_api_dl
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Policy API project, the fine-tuning study (integrations/policy_api/dl.py): 12 student LoRA runs (3 seeds, data
# size, LoRA rank, learning rate) with train and validation curves and early stopping, and 3 Florence-2 LoRA
# runs with three box encodings. Then the three base-setting adapters become the student adapters of the run
# (RUN/lora/seed0-2), and the predictions and metrics of slurms/policy_api_pipeline.sh follow on the test clips.
# Guide: integrations/policy_api/README.md. Submit from the repository root:
#
#   tools/submit.sh --test-only slurms/policy_api_dl.sh
#   tools/submit.sh --export=ALL,RUN=RUN_FOLDER,EPOCHS=2,ONLY=base_seed0+florence_pixels,PREDICT=0 \
#       slurms/policy_api_dl.sh                                                   # smoke run, about 15 min
#   tools/submit.sh --export=ALL,RUN=RUN_FOLDER slurms/policy_api_dl.sh
#
# Variables:
#   RUN        run folder of slurms/policy_api_pipeline.sh with teacher.jsonl. Required.
#   EPOCHS     epochs of each student run. Default 12.
#   PER_GPU    runs at the same time on each GPU. Default 3 (uses ~80 % of 141 GB without OOM).
#   MEM_FRACTION  PyTorch memory cap of each run, a fraction of the GPU. Default 0.33.
#   ONLY       run names of dl.py, joined with + (python -m integrations.policy_api.dl plan). Default: all.
#   PREDICT    1: link the base-setting adapters to RUN/lora/seed0-2, then the predict and evaluate stages of
#              slurms/policy_api_pipeline.sh. Default 1.
#   GPUS       GPU indices. Default: CUDA_VISIBLE_DEVICES, else 0,1,2,3.
#   HOST_NOTE  text stored in RUN/dl/status.json: where the runs ran and what else ran on the GPUs.
#   TENSORBOARD_ROOT  event files go to $TENSORBOARD_ROOT/policy_api/dl_<run>_<job>. Default $IMV_DATA/tensorboard.
#   The script also runs as a step of another job (srun --jobid=J --overlap ...); then set POLICY_API_JOB.
#   Runtime and folders: integrations/policy_api/job_env.sh (POLICY_API_ROOT, RUNTIME, VLLM_IMAGE, OMP_THREADS).
#
# Output: RUN/dl/<run>/train.json, RUN/dl/florence_<encoding>/, results/dl.json, figures/dl_*.png.

REPO=${SLURM_SUBMIT_DIR:-$PWD}
source "$REPO/tools/env.sh"
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
cd "$REPO" || exit 1
source integrations/policy_api/job_env.sh
[[ -n ${RUN:-} && -f $RUN/teacher.jsonl ]] || { echo "RUN must be a run folder with teacher.jsonl"; exit 1; }
EPOCHS=${EPOCHS:-12}
PER_GPU=${PER_GPU:-3}
MEM_FRACTION=${MEM_FRACTION:-0.33}
PREDICT=${PREDICT:-1}
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}
HOST_NOTE=${HOST_NOTE:-}
check_runtime || exit 1
step() { echo "[policy_api_dl] $(date +%H:%M:%S) $*"; }
mkdir -p "$RUN/dl" || exit 1

step "job $JOB node $(hostname) runtime $RUNTIME run $RUN epochs $EPOCHS per GPU $PER_GPU"
nvidia-smi -i "$GPUS" --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv,noheader,nounits -lms 1000 > "$RUN/dl/gpu.csv" &
SMI=$!
ARGS=(--labels "$RUN/teacher.jsonl" --out "$RUN/dl" --gpus "$GPUS" --per-gpu "$PER_GPU" --epochs "$EPOCHS"
      --mem-fraction "$MEM_FRACTION" --host-note "$HOST_NOTE")
[[ -n ${ONLY:-} ]] && ARGS+=(--only "$ONLY")
pyrun -m integrations.policy_api.dl run "${ARGS[@]}"
kill $SMI 2>/dev/null
step "report: results/dl.json and figures"
pyrun -m integrations.policy_api.dl report --out "$RUN/dl" || exit 1

if (( PREDICT )); then
  mkdir -p "$RUN/lora"
  for s in 0 1 2; do
    [[ -f $RUN/dl/base_seed$s/adapter_config.json ]] || { echo "missing $RUN/dl/base_seed$s"; exit 1; }
    ln -sfn "../dl/base_seed$s" "$RUN/lora/seed$s"
  done
  step "predictions and metrics with the base-setting adapters (slurms/policy_api_pipeline.sh)"
  STAGES="predict evaluate" OUT=$RUN bash slurms/policy_api_pipeline.sh || exit 1
fi
step "done"
