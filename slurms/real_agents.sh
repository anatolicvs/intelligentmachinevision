#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --job-name=real_agents
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# REAL lesson (integrations/real_agents/README.md) on one CPU node:
#   1. the audit of the released episodes and the scripted agents
#   2. the training sweep: each variant with each seed, one process for each run
# Submit from the repository root:
#
#   tools/submit.sh slurms/real_agents.sh
#   tools/submit.sh --export=ALL,SEEDS=2,STEPS=40,OUT=pilot.json slurms/real_agents.sh     # short check
#
# Variables: SEEDS (default 16), STEPS (default 150), OUT (default sweep.json).
# Outputs: integrations/real_agents/results/{audit.json,sweep.json}
# Needs: the pixi environment pora and the submodule third_party/REAL.

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
cd "$REPO"
WORKERS=$(($(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) / 2))
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore
PY=(pixi run --frozen -e pora python -m integrations.real_agents.experiments)
"${PY[@]}" audit &
"${PY[@]}" sweep --seeds "${SEEDS:-16}" --steps "${STEPS:-150}" --workers "$WORKERS" --out "${OUT:-sweep.json}"
wait
