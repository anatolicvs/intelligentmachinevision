#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# imv-gpu: default  # one GPU with 40 GB of memory or more (A100 40GB, L40S, H100, H200); see "GPU" below
#SBATCH --job-name=openpi_lesson
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The openpi model lesson (integrations/openpi/README.md): the GPU part, with the real weights.
#   data      one LIBERO frame through each upstream transform and the actions back (CPU, no weights)
#   model     one call of pi05_libero in its steps, then the experiments (steps, prompt, cameras, noise, state)
#   finetune  some hundred LoRA steps of pi0 with the training step of openpi (two learning-rate schedules)
#   tests     the tests of the lesson in the openpi environment, with the weights
# Submit from the repository root:
#
#   tools/submit.sh slurms/openpi_lesson.sh
#   tools/submit.sh --export=ALL,STAGES="model tests" slurms/openpi_lesson.sh
#
# GPU: nvidia-smi showed 8.8 GB in the model stage and 33.4 GB in the finetune stage on one H200. JAX itself
# reported a peak of 6.9 GB and 18.5 GB (integrations/openpi/results/). The script uses one GPU also on a
# node with more. Not run on a GPU with 40 GB: the values above say that it fits.
#
# Install one time (node with internet): the install block of slurms/vla_libero_eval.sh gives the openpi
# environment and the checkpoint pi05_libero; the one of slurms/vla_libero_train_check.sh gives pi0_base, the
# LIBERO demonstrations in LeRobot format and the normalization statistics of the LoRA config.
#   STAGES       stages to run, with spaces between them. Default "data model finetune tests"
#   FRAMES       frames for the experiments. Default 32
#   STEPS        LoRA steps for each schedule. Default 200
#   BATCH        batch size of the LoRA steps. Default 8
#   OUT_DIR      folder for the result files. Default integrations/openpi/results
#   OPENPI_ROOT  Default $IMV_DATA/openpi (venv/, checkpoints/, hf_home/lerobot/, train/assets/)
# Outputs: $OUT_DIR/data_path.json, real_model.json, finetune_probe.json

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual}
OPENPI_ROOT=${OPENPI_ROOT:-$IMV_DATA/openpi}
STAGES=${STAGES:-data model finetune tests}
FRAMES=${FRAMES:-32}
STEPS=${STEPS:-200}
BATCH=${BATCH:-8}
OUT_DIR=${OUT_DIR:-$REPO/integrations/openpi/results}
PY=$OPENPI_ROOT/venv/bin/python
CHECKPOINT=$OPENPI_ROOT/checkpoints/pi05_libero
BASE_PARAMS=$OPENPI_ROOT/checkpoints/pi0_base/params
DATASET=$OPENPI_ROOT/hf_home/lerobot/physical-intelligence/libero
LORA_ASSETS=$OPENPI_ROOT/train/assets/pi0_libero_low_mem_finetune

[[ -x $PY ]] || { echo "[openpi_lesson] $PY is missing. See the install block of slurms/vla_libero_eval.sh." >&2; exit 2; }
for NEED in "$CHECKPOINT/params" "$DATASET/meta/info.json"; do
    [[ -e $NEED ]] || { echo "[openpi_lesson] missing: $NEED. See the header of this script." >&2; exit 2; }
done
mkdir -p "$OUT_DIR" "$OPENPI_ROOT/cache"
export OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data
export HF_HOME=$OPENPI_ROOT/hf_home
export HF_LEROBOT_HOME=$OPENPI_ROOT/hf_home/lerobot
export XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_openpi
export WANDB_MODE=disabled                   # no run data leaves the cluster
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX takes GPU memory as needed, so the reported memory is the real use
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1                      # all files are on disk
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}   # one GPU: openpi would use all of them

ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk '{print $NF}') || true
export IMV_NODE_ALIAS=${ALIAS:-node-unknown}
IMV_GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) || { echo "no GPU" >&2; exit 2; }
export IMV_GPU_NAME
OPENPI_COMMIT=$(git -C "$REPO/third_party/openpi" rev-parse --short HEAD)
export OPENPI_COMMIT
echo "[openpi_lesson] job $JOB on $IMV_NODE_ALIAS, GPU $IMV_GPU_NAME, openpi commit $OPENPI_COMMIT, stages $STAGES"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

STATUS=0
run() {  # run NAME COMMAND...: one stage; a failure does not stop the next stage
    local NAME=$1 T0
    shift
    T0=$(date +%s)
    "$@"
    local CODE=$?
    echo "[openpi_lesson] stage $NAME: exit code $CODE after $(($(date +%s) - T0)) s"
    [[ $CODE -eq 0 ]] || STATUS=1
}

if [[ " $STAGES " == *" data "* ]]; then
    JAX_PLATFORMS=cpu run data "$PY" -m integrations.openpi.data_path --dataset "$DATASET" \
        --assets "$CHECKPOINT/assets" --delta-assets "$LORA_ASSETS" --out "$OUT_DIR/data_path.json"
fi
if [[ " $STAGES " == *" model "* ]]; then
    run model "$PY" -m integrations.openpi.real_model --checkpoint "$CHECKPOINT" --dataset "$DATASET" \
        --frames "$FRAMES" --out "$OUT_DIR/real_model.json"
fi
if [[ " $STAGES " == *" finetune "* ]]; then
    if [[ -e $BASE_PARAMS && -e $LORA_ASSETS ]]; then
        rm -f "$OUT_DIR/finetune_probe.json"
        for ARM in "config_schedule -1" "short_warmup 20"; do
            # shellcheck disable=SC2086
            set -- $ARM
            run "finetune_$1" "$PY" -m integrations.openpi.finetune_probe --base-params "$BASE_PARAMS" \
                --assets "$LORA_ASSETS" --dataset "$DATASET" --scripts "$REPO/third_party/openpi/scripts" \
                --arm "$1" --warmup "$2" --steps "$STEPS" --batch "$BATCH" --out "$OUT_DIR/finetune_probe.json"
        done
    else
        echo "[openpi_lesson] stage finetune skipped: pi0_base or the statistics are missing. See the header."
        STATUS=1
    fi
fi
if [[ " $STAGES " == *" tests "* ]]; then
    IMV_OPENPI_CHECKPOINT=$CHECKPOINT IMV_OPENPI_DATASET=$DATASET run tests "$PY" -m pytest integrations/openpi/tests \
        -q -rs -p no:cacheprovider
fi
echo "[openpi_lesson] exit code $STATUS; results in $OUT_DIR"
exit $STATUS
