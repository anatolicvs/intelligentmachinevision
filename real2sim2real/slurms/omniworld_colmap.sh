#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --array=0-2
#SBATCH --job-name=omniworld_colmap
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# CPU part of the OmniWorld-Game geometry benchmark (real2sim2real/benchmarks/omniworld/README.md):
# capture.images and poses.colmap on each sequence. COLMAP needs no GPU, so no GPU node waits for it.
# Each array task takes every third sequence. A finished sequence is skipped, so a second submit continues.
#
#   RUN=$IMV_DATA/omniworld/runs/main
#   sbatch --export=ALL,RUN=$RUN real2sim2real/slurms/omniworld_colmap.sh
#
# Variables: RUN (required), WORKERS (default: one for each 16 CPUs).
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
: "${RUN:?set RUN to the run folder}"
PY=$IMV_DATA/real2sim2real/envs/gsplat/bin/python
WORKERS=${WORKERS:-$(($(nproc) / 16 > 0 ? $(nproc) / 16 : 1))}
shard="${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}"
echo "[omniworld_colmap] shard $shard, $WORKERS workers on $(nproc) CPUs $(date -Is)"
env -u PYTHONPATH "$PY" -m real2sim2real.benchmarks.omniworld.run poses --out "$RUN" --shard "$shard" --workers "$WORKERS"
echo "[omniworld_colmap] done $(date -Is)"
