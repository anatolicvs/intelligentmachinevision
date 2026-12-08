#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
#SBATCH --job-name=ai4animation_lesson
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# AI4Animation lesson (integrations/ai4animation/README.md), headless on a CPU node:
#   1. the experiments E1 to E5 and their figures
#   2. the upstream check: the upstream framework without a display (skipped when UPSTREAM_PYTHON does not exist)
#   3. the tables of the README from the results files
#   4. the tests
# Submit from the repository root:
#
#   tools/submit.sh slurms/ai4animation_lesson.sh
#   tools/submit.sh --export=ALL,QUICK=1 slurms/ai4animation_lesson.sh     # short training, writes no results
#
# Variables:
#   QUICK            1 runs the experiments with short training and writes no results file. Default 0.
#   UPSTREAM_PYTHON  a Python with the upstream requirements (README, section 9).
#                    Default $IMV_DATA/ai4animationpy/venv/bin/python
#   THREADS          threads of PyTorch. Default 2.
# Outputs: integrations/ai4animation/results/{results.json, upstream_check.json}, figures/0*.png (not with QUICK=1)
# Needs: the pixi environment pora, the submodules third_party/mujoco_menagerie and third_party/ai4animationpy.
# The animation figures/demo.gif needs a renderer: run "python -m integrations.ai4animation.demo" on a machine with EGL.

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
QUICK=${QUICK:-0}
THREADS=${THREADS:-2}
UPSTREAM_PYTHON=${UPSTREAM_PYTHON:-$IMV_DATA/ai4animationpy/venv/bin/python}
JOB=${SLURM_JOB_ID:-local}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_ai4animation_lesson
cd "$REPO"
HOST_LABEL=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname)" 2>/dev/null | awk 'END {print $NF}')
HOST_LABEL=${HOST_LABEL:-node}
RUN="pixi run --frozen -e pora python"
echo "[ai4animation_lesson] job $JOB on $HOST_LABEL, threads $THREADS, quick $QUICK"

echo "[ai4animation_lesson] 1. experiments"
SECONDS=0
if [[ "$QUICK" == "1" ]]; then
  $RUN -m integrations.ai4animation.experiments --quick
else
  $RUN -m integrations.ai4animation.experiments
fi
echo "[ai4animation_lesson] experiments: $SECONDS s"

echo "[ai4animation_lesson] 2. upstream check"
if [[ -x "$UPSTREAM_PYTHON" && "$QUICK" != "1" ]]; then
  SECONDS=0
  PYTHONPATH="$REPO/third_party/ai4animationpy:$REPO" "$UPSTREAM_PYTHON" -m integrations.ai4animation.upstream_check
  echo "[ai4animation_lesson] upstream check: $SECONDS s"
else
  echo "[ai4animation_lesson] skipped: no Python at UPSTREAM_PYTHON, or QUICK=1"
fi

if [[ "$QUICK" != "1" ]]; then
  echo "[ai4animation_lesson] 3. README tables"
  $RUN -m integrations.ai4animation.report --write
fi

echo "[ai4animation_lesson] 4. tests"
$RUN -m pytest -q -p no:cacheprovider integrations/ai4animation
echo "[ai4animation_lesson] done"
