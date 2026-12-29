#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# GPU: bfloat16: an Ampere GPU or newer; the comparison uses one GPU
#SBATCH --job-name=r2s_splats
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# AnySplat, gsplat, 3DGRUT and ArtiFixer3D on the same hidden photos (real2sim2real/experiments/splat_methods.py):
#
#   sbatch --export=ALL,RUN=FOLDER real2sim2real/slurms/r2s_splat_methods.sh
#
# Install once, with internet: bash integrations/anysplat/install_env.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
: "${RUN:?set RUN to a finished run folder}"
export HF_HOME=$IMV_DATA/anysplat/hf_home TORCH_HOME=$IMV_DATA/anysplat/torch_home HF_HUB_OFFLINE=1 PYTHONPATH=$PWD PYTHONNOUSERSITE=1
"$IMV_DATA/anysplat/venv/bin/python" -W ignore -m real2sim2real.experiments.splat_methods --run "$RUN" \
  --out "${RESULTS:-$RUN/splat_methods.json}" --pictures "$RUN/splat_methods" ${EXTRA:-}
echo "[splats] done"
