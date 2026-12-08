#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --job-name=mppi_lesson
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# MPPI lesson (fundamentals/mppi/README.md), headless on a CPU node:
#   1. the experiments E1 to E7 and the animations
#   2. the tests
#   3. the notebook fundamentals/mppi/mppi_path_tracking.ipynb, top to bottom, in an empty folder
#   4. a comparison of the numbers of step 1 with the numbers of step 3 (timing is not compared)
# Submit from the repository root:
#
#   tools/submit.sh slurms/mppi_lesson.sh
#   tools/submit.sh --export=ALL,QUICK=1 slurms/mppi_lesson.sh     # reduced mode: about 2 minutes
#
# Variables:
#   QUICK    1 runs the reduced mode and writes nothing into the repository. Default 0.
#   WORKERS  parallel processes of the experiments. Default SLURM_CPUS_PER_TASK (32).
#   RUNS     folder for the executed notebook. Default $IMV_DATA/mppi/runs
# Outputs: fundamentals/mppi/figures/{mppi_results.json, 0*.png, 0*.gif} (not with QUICK=1),
#          $RUNS/notebook_<job>/{mppi_path_tracking.run.ipynb, mppi_out/}
# Needs: the pixi environment pora. The notebook installs nothing there: each package is present.

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
QUICK=${QUICK:-0}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
RUNS=${RUNS:-$IMV_DATA/mppi/runs}
JOB=${SLURM_JOB_ID:-local}
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_mppi_lesson
cd "$REPO"
HOST_LABEL=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname)" 2>/dev/null | awk 'END {print $NF}')
HOST_LABEL=${HOST_LABEL:-node}
RUN="pixi run --frozen -e pora python"

if [[ "$QUICK" == "1" ]]; then
  OUT=$RUNS/experiments_$JOB
  FLAGS="--quick"
else
  OUT=$REPO/fundamentals/mppi/figures
  FLAGS=""
fi
echo "[mppi_lesson] job $JOB, workers $WORKERS, quick $QUICK"
echo "[mppi_lesson] 1. experiments -> $OUT"
SECONDS=0
$RUN -m fundamentals.mppi.experiments --host "$HOST_LABEL" --workers "$WORKERS" --out "$OUT" $FLAGS
echo "[mppi_lesson] experiments: $SECONDS s"

echo "[mppi_lesson] 2. tests"
$RUN -m pytest -q -p no:cacheprovider fundamentals/mppi

RUN_DIR=$RUNS/notebook_$JOB
echo "[mppi_lesson] 3. notebook -> $RUN_DIR"
mkdir -p "$RUN_DIR"
cp fundamentals/mppi/mppi_path_tracking.ipynb "$RUN_DIR/"
SECONDS=0
(
  cd "$RUN_DIR"
  env -u PYTHONPATH MPPI_QUICK="$QUICK" MPPI_WORKERS="$WORKERS" MPPI_HOST="$HOST_LABEL" \
    pixi run --manifest-path "$REPO/pixi.toml" --frozen -e pora jupyter nbconvert --to notebook --execute \
    mppi_path_tracking.ipynb --output mppi_path_tracking.run.ipynb --ExecutePreprocessor.timeout=3600
)
echo "[mppi_lesson] notebook: $SECONDS s"

echo "[mppi_lesson] 4. the notebook against the experiments"
$RUN -m fundamentals.mppi.experiments --compare "$OUT/mppi_results.json" "$RUN_DIR/mppi_out/mppi_results.json"
echo "[mppi_lesson] done"
