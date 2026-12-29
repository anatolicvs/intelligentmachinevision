#!/bin/bash
#SBATCH --time=0-00:30:00
#SBATCH --nodes=1
#SBATCH --job-name=reward_kl
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Experiments of the lesson reinforcement_learning/reward_kl on a CPU node: 24 training runs, one core each.
# Submit from the repository root: sbatch slurms/reward_kl.sh
set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
pixi run --frozen python -m pytest -q -p no:cacheprovider reinforcement_learning/reward_kl/tests
time pixi run --frozen python -m reinforcement_learning.reward_kl.experiments
