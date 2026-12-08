#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --job-name=physics_priors
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Lesson on physics priors (fundamentals/physics_priors/README.md), headless on a CPU node:
#   1. the statistics of the survey catalog and the experiments E1 to E7, with the figures
#   2. the generated documents: MAP.md, READING_LIST.md and the tables of README.md
#   3. the tests
# Submit from the repository root:
#
#   tools/submit.sh slurms/physics_priors.sh
#   tools/submit.sh --export=ALL,QUICK=1 slurms/physics_priors.sh     # reduced mode: about 1 minute
#
# Variables:
#   QUICK    1 runs the reduced mode and writes nothing into the repository. Default 0.
#   WORKERS  parallel processes of the experiments. Default SLURM_CPUS_PER_TASK (16).
#   EXPERIMENTS  0 skips step 1 and keeps the results files of the repository. Default 1.
#   TESTS    0 skips the steps 2 and 3. Default 1.
#   RUNS     folder for the outputs of the reduced mode. Default $IMV_DATA/physics_priors/runs
# Outputs: fundamentals/physics_priors/results/{catalog_stats.json, physics_priors_results.json, curves.json},
#          fundamentals/physics_priors/figures/0*.png (not with QUICK=1)
# Needs: the pixi environment pora, and the submodule third_party/survey-physics-embedded-robot-learning
#        for the statistics of the catalog.

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
QUICK=${QUICK:-0}
TESTS=${TESTS:-1}
EXPERIMENTS=${EXPERIMENTS:-1}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
RUNS=${RUNS:-$IMV_DATA/physics_priors/runs}
JOB=${SLURM_JOB_ID:-local}
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_physics_priors
cd "$REPO"
HOST_LABEL=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname)" 2>/dev/null | awk 'END {print $NF}')
HOST_LABEL=${HOST_LABEL:-node}
RUN="pixi run --frozen -e pora python"

echo "[physics_priors] job $JOB, workers $WORKERS, quick $QUICK"
SECONDS=0
if [[ "$EXPERIMENTS" != "1" ]]; then
  echo "[physics_priors] 1. experiments: skipped, the results files stay"
elif [[ "$QUICK" == "1" ]]; then
  OUT=$RUNS/experiments_$JOB
  echo "[physics_priors] 1. experiments, reduced mode -> $OUT"
  $RUN -m fundamentals.physics_priors.experiments --quick --host "$HOST_LABEL" --workers "$WORKERS" --out "$OUT"
else
  echo "[physics_priors] 1. experiments -> fundamentals/physics_priors/results"
  $RUN -m fundamentals.physics_priors.experiments --host "$HOST_LABEL" --workers "$WORKERS"
fi
echo "[physics_priors] experiments: $SECONDS s"

if [[ "$TESTS" == "1" ]]; then
  if [[ "$QUICK" != "1" ]]; then
    echo "[physics_priors] 2. generated documents"
    $RUN -m fundamentals.physics_priors.report --write
    $RUN -m fundamentals.physics_priors.report --check
  fi
  echo "[physics_priors] 3. tests"
  $RUN -m pytest -q -p no:cacheprovider fundamentals/physics_priors
fi
echo "[physics_priors] done"
