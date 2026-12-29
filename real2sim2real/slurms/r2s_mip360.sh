#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
# GPU: one Mip-NeRF 360 scene per GPU, all GPUs of the node
#SBATCH --job-name=r2s_mip360
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Mip-NeRF 360 remove-and-hold scenario (real2sim2real/experiments/mipnerf360_hold.py). From the repository root:
#
#   sbatch real2sim2real/slurms/r2s_mip360.sh
#   sbatch --export=ALL,STAGES="robot expert",SCENE_NAME=counter,ROBOT=tidybot,TARGET=white_candle real2sim2real/slurms/r2s_mip360.sh
#
# Data: $IMV_DATA/real2sim2real/mipnerf360/360_v2 (360_v2.zip of the Mip-NeRF 360 page, unpacked). Install once:
#   bash real2sim2real/envs/core.sh && bash real2sim2real/envs/gsplat.sh && bash real2sim2real/envs/seg.sh
#
# Stages (STAGES):
#   prepare      the chain from photos to an exported MuJoCo scene, one scene per GPU (SCENES)
#   feasibility  extents, widths, masses, reach and the scale check of every prepared scene (CPU)
#   robot        robot.$ROBOT with task_type remove_and_hold and target $TARGET in scene $SCENE_NAME
#   expert       the scripted expert on seeds 0-49 and 1000-1199 -> results/mipnerf360_<scene>_<robot>.json
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
STAGES=${STAGES:-"prepare feasibility"}
SCENES=${SCENES:-"counter kitchen bonsai room garden"}
ROOT=${ROOT:-$IMV_DATA/real2sim2real/scenes/mipnerf360}
MAX_FRAMES=${MAX_FRAMES:-300}
RECON_STEPS=${RECON_STEPS:-7000}
SCENE_NAME=${SCENE_NAME:-counter}
ROBOT=${ROBOT:-tidybot}
TARGET=${TARGET:-white_candle}
PY=$IMV_DATA/real2sim2real/envs/core/bin/python
export MUJOCO_GL=egl PYTHONPATH=$REPO TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export HF_HOME=${HF_HOME:-$IMV_DATA/hf_home} TORCH_HOME=${TORCH_HOME:-$IMV_DATA/real2sim2real/torch_home}
OUT=$REPO/real2sim2real/results
R=$IMV_DATA/real2sim2real/runs/mip360_${SLURM_JOB_ID:-local}
mkdir -p "$R" "$OUT" "$ROOT"
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
NCPU=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
if ((NGPU > 0)); then
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$R/gpu_util.csv" &
  SMI=$!
  trap 'kill $SMI 2>/dev/null || true' EXIT
fi
for stage in $STAGES; do
  echo "[r2s_mip360] stage $stage $(date -Is)"
  case $stage in
    prepare)
      i=0; PIDS=()
      for sc in $SCENES; do
        CUDA_VISIBLE_DEVICES=$((i % NGPU)) "$PY" -m real2sim2real.experiments.mipnerf360_hold prepare --scene "$sc" \
          --root "$ROOT" --max-frames "$MAX_FRAMES" --recon-steps "$RECON_STEPS" > "$R/prepare_$sc.log" 2>&1 &
        PIDS+=($!); i=$((i + 1))
      done
      wait "${PIDS[@]}"  # not a bare wait: the GPU monitor never ends
      for sc in $SCENES; do tail -1 "$R/prepare_$sc.log"; done ;;
    feasibility) "$PY" -m real2sim2real.experiments.mipnerf360_hold feasibility --root "$ROOT" --scenes $SCENES \
        --out "$OUT/mipnerf360_feasibility.json" || exit 1 ;;
    robot) "$PY" -m real2sim2real.experiments.mipnerf360_hold robot --scene-dir "$ROOT/$SCENE_NAME" --robot "$ROBOT" \
        --target "$TARGET" || exit 1 ;;
    expert) "$PY" -m real2sim2real.experiments.mipnerf360_hold expert --scene-dir "$ROOT/$SCENE_NAME" --robot "$ROBOT" \
        --workers "$((NCPU > 8 ? NCPU - 4 : NCPU))" --out "$OUT/mipnerf360_${SCENE_NAME}_${ROBOT}.json" || exit 1 ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo "[r2s_mip360] done $(date -Is)"
