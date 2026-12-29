#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
# GPU: bfloat16 and 48 GB
#SBATCH --job-name=r2s_tokstart
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Run TokenGS on a finished scene, then train our splat from its 3D Gaussians and from depth points
# (real2sim2real/experiments/tokengs_start.py):
#
#   sbatch --export=ALL,RUN=RUN_FOLDER,OUT=FOLDER real2sim2real/slurms/r2s_tokengs_start.sh      (RUN_FOLDER/scene is the scene)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
: "${RUN:?}" "${OUT:?}"
mkdir -p "$OUT"
E=${R2S_ROOT:-$IMV_DATA/real2sim2real}/envs
export PYTHONPATH=$PWD PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
START="python -m real2sim2real.experiments.tokengs_start"
CUDA_VISIBLE_DEVICES=0 "$E/tokengs/venv/bin/"$START network "$RUN" "$OUT"
(for s in depth tokengs0 tokengs5; do CUDA_VISIBLE_DEVICES=0 "$E/gsplat/bin/"$START "$RUN" $s "$OUT"; done) & A=$!
(for s in tokengs15 tokengs50; do CUDA_VISIBLE_DEVICES=1 "$E/gsplat/bin/"$START "$RUN" $s "$OUT"; done) & B=$!
wait $A; wait $B
"$E/core/bin/"$START table "$OUT"
