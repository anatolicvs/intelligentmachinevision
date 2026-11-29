#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxcpu
#SBATCH --job-name=mcl
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Map-based Monte Carlo localization (Freiburg SS23, lectures 06, 07, 09, 15; sheets 04-06), headless:
# tests, then the serial experiments (timing, samplers, motion and sensor models), then 3,400 filter runs (CPU).
# Lesson: fundamentals/mcl/README.md. Submit from the repository root:
#
#   sbatch slurms/mcl.sh
#   sbatch --export=ALL,QUICK=1 slurms/mcl.sh     # smoke test: 3 seeds, fewer settings, about 3 minutes
#
# Variables:
#   QUICK     1 runs the smoke test only. Default 0.
#   WORKERS   parallel processes. Default SLURM_CPUS_PER_TASK (32).
# Outputs: fundamentals/mcl/figures/{mcl_results.json, 0*.png, 10_lime_room.png}; QUICK=1 writes figures/quick/

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
QUICK=${QUICK:-0}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_mcl
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

source /etc/profile.d/modules.sh
module load maxwell pixi
cd "$REPO"
echo "[mcl] host $(hostname), job ${SLURM_JOB_ID:-local}, workers $WORKERS, quick $QUICK"
pixi run --frozen -e pora python -m pytest -q -p no:cacheprovider fundamentals/mcl/tests
if [[ "$QUICK" == "1" ]]; then
    pixi run --frozen -e pora python -m fundamentals.mcl.experiments --workers "$WORKERS" --quick
else
    pixi run --frozen -e pora python -m fundamentals.mcl.experiments --workers "$WORKERS"
fi
echo "[mcl] done"
