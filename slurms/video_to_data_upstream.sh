#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# imv-gpu: default  # one GPU; phase C ran on a GPU with 40 GB with 1024 worlds
#SBATCH --job-name=video_to_data_upstream
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Run the part of nvidia-isaac/video_to_data that needs no container, no Isaac Sim and no gated model:
# FlashCHORD (third_party/video_to_data/robotic_grounding/flash_chord, unchanged), on one GPU.
# Lesson and results: integrations/video_to_data/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/video_to_data_upstream.sh
#   tools/submit.sh --export=ALL,PHASES=AB slurms/video_to_data_upstream.sh               # tests and oracle only
#   tools/submit.sh --export=ALL,PHASES=E,RUN=FOLDER slurms/video_to_data_upstream.sh     # evaluate FOLDER again
#
# Phases:
#   A  the upstream test suite of FlashCHORD, all markers (gpu, sequence_data, slow).
#   B  the oracle of the lesson on the GPU: upstream Warp kernels against the NumPy code of the lesson.
#   C  a short FlashSAC training on the tissue-box sequence that upstream ships. This is a check that the
#      training runs here. It is not a repeat of a published run: the published recipe has 4096 worlds and
#      250,003,456 steps.
#   E  the upstream evaluation of the last policy checkpoint in $RUN/sharpa_short. Upstream writes two files for
#      each checkpoint: policy_<steps>.safetensors for evaluation and state_<steps>.safetensors to continue.
#
# Variables:
#   PHASES        letters of the phases to run. Default ABCE.
#   TRAIN_STEPS   environment steps of phase C. Default 20000768. It must be a multiple of WORLDS.
#   WORLDS        parallel worlds of phase C. Default 1024.
#   TEST_MINUTES  time limit of phase A. Default 45.
#   TRAIN_MINUTES time limit of phase C. Default 50.
#   V2D           data folder. Default $IMV_DATA/video_to_data
#   PY            Python of the uv environment. Default $V2D/venv/bin/python
#   RUN           output folder. Default $V2D/runs/<job id>
# Outputs: $RUN/pytest_flash_chord.log and .xml, $RUN/train.log, $RUN/sharpa_short/ (checkpoints),
#          $RUN/evaluation.json, $RUN/job.json, and integrations/video_to_data/results/upstream_gpu.json.
#
# Install the environment once, on a login node (it needs the network), from the repository root:
#   source tools/env.sh                    # pixi and IMV_DATA from your site file
#   D=$IMV_DATA/video_to_data
#   export UV_CACHE_DIR=$D/uv_cache UV_PYTHON_INSTALL_DIR=$D/uv_python UV_LINK_MODE=copy
#   pixi exec uv venv --python 3.11 $D/venv
#   cd third_party/video_to_data/robotic_grounding/flash_chord
#   VIRTUAL_ENV=$D/venv pixi exec uv sync --active --frozen --extra train --extra dev --no-install-project
# The wheels need an NVIDIA driver of version 580 or newer (upstream flash_chord/README.md).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"

PHASES=${PHASES:-ABCE}
TRAIN_STEPS=${TRAIN_STEPS:-20000768}
WORLDS=${WORLDS:-1024}
TEST_MINUTES=${TEST_MINUTES:-45}
TRAIN_MINUTES=${TRAIN_MINUTES:-50}
V2D=${V2D:-$IMV_DATA/video_to_data}
PY=${PY:-$V2D/venv/bin/python}
RUN=${RUN:-$V2D/runs/${SLURM_JOB_ID:-local}}
FC=$REPO/third_party/video_to_data/robotic_grounding/flash_chord
SEQ=$REPO/third_party/video_to_data/robotic_grounding/source/robotic_grounding/robotic_grounding/assets/human_motion_data/ego_recon/processed/sequence_id=tissue_box_simple/robot_name=sharpa_wave
mkdir -p "$RUN"
export WARP_CACHE_PATH=$V2D/warp_cache XDG_CACHE_HOME=$V2D/cache PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH=$FC/src:$REPO WANDB_MODE=disabled MUJOCO_GL=egl

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN/gpu.txt"

summary=()
if [[ $PHASES == *A* ]]; then
  echo "== phase A: upstream tests"
  start=$(date +%s)
  (cd "$FC" && timeout "${TEST_MINUTES}m" "$PY" -m pytest -q -p no:cacheprovider --junitxml="$RUN/pytest_flash_chord.xml" \
    -o junit_family=xunit2 tests) > "$RUN/pytest_flash_chord.log" 2>&1
  summary+=(--test-exit "$?" --test-seconds "$(($(date +%s) - start))")
  tail -n 15 "$RUN/pytest_flash_chord.log"
fi

if [[ $PHASES == *B* ]]; then
  echo "== phase B: oracle on the GPU"
  "$PY" -m integrations.video_to_data.upstream_oracle --device cuda:0 --out "$RUN/upstream_oracle_gpu.json" > "$RUN/oracle.log" 2>&1
  summary+=(--oracle-exit "$?")
  tail -n 3 "$RUN/oracle.log"
fi

if [[ $PHASES == *C* ]]; then
  echo "== phase C: short FlashSAC training, $TRAIN_STEPS steps, $WORLDS worlds"
  start=$(date +%s)
  (cd "$FC" && timeout "${TRAIN_MINUTES}m" "$PY" scripts/train_flash_sac.py experiment=sharpa_flash_sac \
    "task.parquet='$SEQ'" reset.seed=42 logging.mode=disabled "output_dir=$RUN/sharpa_short" \
    scene.world_count="$WORLDS" training.total_environment_steps="$TRAIN_STEPS" \
    "hydra.run.dir=$RUN/hydra_train") > "$RUN/train.log" 2>&1
  summary+=(--train-exit "$?" --train-seconds "$(($(date +%s) - start))" --steps "$TRAIN_STEPS" --worlds "$WORLDS")
  tail -n 8 "$RUN/train.log"
fi

if [[ $PHASES == *E* ]]; then
  echo "== phase E: upstream evaluation of the last policy checkpoint"
  ckpt=$(find "$RUN/sharpa_short" -type f -name "policy_*.safetensors" 2>/dev/null | sort -V | tail -n 1)
  if [[ -n $ckpt ]]; then
    start=$(date +%s)
    (cd "$FC" && timeout 20m "$PY" scripts/evaluate_policy.py "evaluation.checkpoint=$ckpt" \
      evaluation.world_count="$WORLDS" "evaluation.metrics_output=$RUN/evaluation.json" \
      "hydra.run.dir=$RUN/hydra_eval") > "$RUN/evaluate.log" 2>&1
    summary+=(--eval-exit "$?" --eval-seconds "$(($(date +%s) - start))" --eval-checkpoint "$(basename "$ckpt")")
    tail -n 30 "$RUN/evaluate.log"
  else
    echo "no policy checkpoint in $RUN/sharpa_short"
  fi
fi

"$PY" -m integrations.video_to_data.upstream_summary "$RUN" "${summary[@]}"
