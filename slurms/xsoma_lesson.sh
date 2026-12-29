#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --job-name=xsoma_lesson
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The experiments of the XSoma lesson on CPU cores: the small imagination learner of integrations/xsoma.
# 11 variants x 5 seeds of training, the gradient comparison, the world-model comparison, and the figures.
# Guide: integrations/xsoma/README.md. Submit from the repository root:
#
#   sbatch slurms/xsoma_lesson.sh
#
# Variables:
#   WHAT     all (default), learning, gradient, world_model or figures
#   WORKERS  training runs at the same time. Default: the CPU cores of the job.
# Outputs: integrations/xsoma/results/toy_*.json and integrations/xsoma/figures/toy_*.png.
# The job needs no GPU and no network. It uses the pora environment of pixi.toml.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}

WHAT=${WHAT:-all}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
export PYTHONNOUSERSITE=1 JAX_PLATFORMS=cpu
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_$$

echo "[xsoma_lesson] job ${SLURM_JOB_ID:-local}: $WHAT with $WORKERS workers on $(nproc) cores"
pixi run --frozen -e pora python -m integrations.xsoma.experiments "$WHAT" --workers "$WORKERS"
code=$?
echo "[xsoma_lesson] exit $code"
exit $code
