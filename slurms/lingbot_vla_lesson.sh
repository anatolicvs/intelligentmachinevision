#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# imv-gpu: default  # one GPU with 40 GB of memory or more (A100 40GB, L40S, H100, H200); see "GPU" below
#SBATCH --job-name=lingbot_vla_lesson
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The LingBot-VLA lesson (vla/lingbot_vla/README.md).
#   model   one call of the real model LingBot-VLA-4B (post-trained on RoboTwin 2.0) in its steps, then the
#           experiments: steps, noise seeds, prompt, cameras, state. 16 public RoboTwin frames.
#   tiny    trains the small model of the lesson, 7 variants x 4 seeds, on the CPU cores (pixi environment pora).
#           It needs no GPU. The lesson ran it outside Slurm in two calls of 14 processes (seeds 0-1, then 2-3 with
#           --append): 68 and 69 min ("calls" in results/tiny_training.json). One call of 28 runs takes longer.
#   tests   the tests of the lesson: in pora, and the upstream-oracle tests again in the LingBot environment
# Submit from the repository root:
#
#   tools/submit.sh slurms/lingbot_vla_lesson.sh
#   tools/submit.sh --export=ALL,STAGES="model" slurms/lingbot_vla_lesson.sh
#
# Install one time, on a machine with internet: bash vla/lingbot_vla/install_real_model.sh
# It builds $IMV_DATA/lingbot_vla/venv and downloads the checkpoint (16.8 GB), the Qwen2.5-VL-3B-Instruct config
# and tokenizer (no weights), and one RoboTwin 2.0 task in LeRobot v3.0 format (23 MB).
#
# GPU: the model holds 4.2 billion weights; the stage converts them to bfloat16 on the GPU (see results/real_model.json
# for the measured memory). flash-attn 2.8.3 needs an Ampere GPU or newer: no V100.
#   STAGES        stages to run, with spaces between them. Default "model tiny tests"
#   FRAMES        frames for the experiments. Default 16
#   SEEDS         noise seeds for each frame. Default 8
#   WORKERS       processes of the tiny stage (14 runs: 7 variants x 2 seeds). Default 14
#   OUT_DIR       folder for the result files. Default vla/lingbot_vla/results
#   LINGBOT_ROOT  Default $IMV_DATA/lingbot_vla (venv/, checkpoints/, data/)

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual}
LINGBOT_ROOT=${LINGBOT_ROOT:-$IMV_DATA/lingbot_vla}
STAGES=${STAGES:-model tiny tests}
FRAMES=${FRAMES:-16}
SEEDS=${SEEDS:-8}
WORKERS=${WORKERS:-14}
OUT_DIR=${OUT_DIR:-$REPO/vla/lingbot_vla/results}
PY=$LINGBOT_ROOT/venv/bin/python
CHECKPOINT=$LINGBOT_ROOT/checkpoints/lingbot-vla-4b-posttrain-robotwin
QWEN=$LINGBOT_ROOT/checkpoints/Qwen2.5-VL-3B-Instruct
DATASET=$LINGBOT_ROOT/data/robotwin_lerobot_v30/click_bell/aloha-agilex_clean_50

[[ -x $PY ]] || { echo "[lingbot_vla_lesson] $PY is missing. Run vla/lingbot_vla/install_real_model.sh." >&2; exit 2; }
for NEED in "$CHECKPOINT/model.safetensors" "$QWEN/config.json" "$DATASET/meta/info.json"; do
    [[ -e $NEED ]] || { echo "[lingbot_vla_lesson] missing: $NEED. See the header of this script." >&2; exit 2; }
done
mkdir -p "$OUT_DIR"
export HF_HOME=$LINGBOT_ROOT/hf_home
export HF_HUB_OFFLINE=1                       # all files are on disk
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_lingbot
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}   # one GPU

ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk 'END {print $NF}') || true
export IMV_NODE_ALIAS=${ALIAS:-node-unknown}
LINGBOT_COMMIT=$(git -C "$REPO/third_party/lingbot-vla" rev-parse --short HEAD)
export LINGBOT_COMMIT
IMV_GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
if [[ -z $IMV_GPU_NAME && " $STAGES " == *" model "* ]]; then echo "[lingbot_vla_lesson] stage model needs a GPU" >&2; exit 2; fi
echo "[lingbot_vla_lesson] job $JOB on $IMV_NODE_ALIAS, GPU $IMV_GPU_NAME, upstream $LINGBOT_COMMIT, stages $STAGES"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>/dev/null

STATUS=0
run() {  # run NAME COMMAND...: one stage; a failure does not stop the next stage
    local NAME=$1 T0
    shift
    T0=$(date +%s)
    "$@"
    local CODE=$?
    echo "[lingbot_vla_lesson] stage $NAME: exit code $CODE after $(($(date +%s) - T0)) s"
    [[ $CODE -eq 0 ]] || STATUS=1
}

if [[ " $STAGES " == *" model "* ]]; then
    run model "$PY" -m vla.lingbot_vla.real_model --checkpoint "$CHECKPOINT" --qwen "$QWEN" --dataset "$DATASET" \
        --frames "$FRAMES" --seeds "$SEEDS" --out "$OUT_DIR/real_model.json"
fi
if [[ " $STAGES " == *" tiny "* ]]; then
    run tiny pixi run --frozen -e pora python -m vla.lingbot_vla.train --workers "$WORKERS" --out "$OUT_DIR"
fi
if [[ " $STAGES " == *" tests "* ]]; then
    run tests_pora pixi run --frozen -e pora python -m pytest vla/lingbot_vla -q -rs -p no:cacheprovider
    run tests_upstream_env "$PY" -m pytest vla/lingbot_vla -q -rs -p no:cacheprovider -k upstream
fi
echo "[lingbot_vla_lesson] exit code $STATUS; results in $OUT_DIR"
exit $STATUS
