#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxcpu
#SBATCH --job-name=offline_rl_lab
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# NeurIPS 2020 Offline RL Colab, headless: tests, then the three experiments over 5 seeds (200 runs, CPU).
# Lesson: reinforcement_learning/offline_rl/README.md. Submit from the repository root:
#
#   sbatch slurms/offline_rl_lab.sh
#   sbatch --export=ALL,QUICK=1 slurms/offline_rl_lab.sh     # smoke test: 8 runs
#
# Variables:
#   QUICK     1 runs the smoke test only. Default 0.
#   WORKERS   parallel processes. Default SLURM_CPUS_PER_TASK (32).
# Outputs: reinforcement_learning/offline_rl/figures/{offline_rl_results.json, 0*.png}

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
QUICK=${QUICK:-0}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_offline_rl
export OMP_NUM_THREADS=1

source /etc/profile.d/modules.sh
module load maxwell pixi
cd "$REPO/reinforcement_learning"
echo "[offline_rl_lab] host $(hostname), job ${SLURM_JOB_ID:-local}, workers $WORKERS"
pixi run --frozen python -m pytest -q -p no:cacheprovider -W ignore::UserWarning offline_rl/tests
if [[ "$QUICK" == "1" ]]; then
    pixi run --frozen python -m offline_rl.experiments --workers "$WORKERS" --quick
else
    pixi run --frozen python -m offline_rl.experiments --workers "$WORKERS"
fi
echo "[offline_rl_lab] done"
