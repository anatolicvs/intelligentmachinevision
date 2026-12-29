#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
# GPU: uses all GPUs of the node
#SBATCH --job-name=r2s_photos
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# From a few photos to a robot pick, poses.colmap against poses.vggt (real2sim2real/docs/your_own_photos.md).
# Submit from the repository root. An array splits the cases over several nodes:
#   sbatch --array=0-5 --export=ALL,ROOT=$IMV_DATA/real2sim2real/runs/photos_to_pick real2sim2real/slurms/r2s_photos_to_pick.sh
# Then: python -m real2sim2real.experiments.photos_to_pick report --root $ROOT
# Variables: ROOT, KINDS (default: all kinds of photo sets), PROCS (processes for each node, default 3; the same on all nodes of an array), KEEP=--keep (keep the scene folders).
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${ROOT:-$IMV_DATA/real2sim2real/runs/photos_to_pick_${SLURM_JOB_ID:-local}}
export PYTHONPATH=$REPO MUJOCO_GL=egl HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
export HF_HOME=${HF_HOME:-$IMV_DATA/hf_home} TORCH_HOME=${TORCH_HOME:-$IMV_DATA/real2sim2real/torch_home}
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
mkdir -p "$ROOT"
ngpu=$(nvidia-smi -L | wc -l)
per_node=${PROCS:-3}
total=$((per_node * ${SLURM_ARRAY_TASK_COUNT:-1}))
first=$((per_node * ${SLURM_ARRAY_TASK_ID:-0}))
rc=0 pids=()
for ((i = 0; i < per_node; i++)); do
    CUDA_VISIBLE_DEVICES=$((i % ngpu)) MUJOCO_EGL_DEVICE_ID=$((i % ngpu)) "$IMV_DATA/real2sim2real/envs/core/bin/python" \
        -m real2sim2real.experiments.photos_to_pick run --root "$ROOT" --shard $((first + i))/$total ${KEEP:-} ${KINDS:+--kinds $KINDS} \
        > "$ROOT/log_$((first + i)).txt" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
