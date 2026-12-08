#!/bin/bash
#SBATCH --time=0-00:30:00
#SBATCH --nodes=1
#SBATCH --job-name=iterative_mpc
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# imv-gpu: default
#
# Iterative MPC lesson (fundamentals/iterative_mpc/README.md): tests, then the experiments E1 to E8,
# then the demo with the animated dashboard. The controller runs on the CPU. The GPU only renders the
# MuJoCo camera images (MUJOCO_GL=egl). Submit from the repository root:
#
#   tools/submit.sh slurms/iterative_mpc.sh
#   tools/submit.sh --export=ALL,RENDER=0 slurms/iterative_mpc.sh    # no camera images, no GPU needed
#
# Variables:
#   RENDER  0 skips the MuJoCo camera images. Default 1.
#   OUT     folder for the results file and the figures. Default $IMV_DATA/iterative_mpc/run_<job>.
#           Copy its content to fundamentals/iterative_mpc/figures/ to make it the record of the lesson.
# Needs: the pixi environment pora, and the submodule third_party/mpc_python (car model and test oracle).

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
RENDER=${RENDER:-1}
OUT=${OUT:-$IMV_DATA/iterative_mpc/run_${SLURM_JOB_ID:-local}}
cd "$REPO"
mkdir -p "$OUT"
export MUJOCO_GL=egl PYTHONNOUSERSITE=1 MPLBACKEND=Agg
HOST_LABEL=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname)" 2>/dev/null | awk 'END {print $NF}')
RUN="pixi run --frozen -e pora python"

echo "[iterative_mpc] tests"
$RUN -m pytest -q -p no:cacheprovider fundamentals/iterative_mpc

echo "[iterative_mpc] experiments -> $OUT"
if [[ $RENDER == 1 ]]; then
  $RUN -m fundamentals.iterative_mpc.experiments --host "${HOST_LABEL:-node}" --out "$OUT"
else
  $RUN -m fundamentals.iterative_mpc.experiments --host "${HOST_LABEL:-node}" --out "$OUT" --no-render
fi

echo "[iterative_mpc] demo"
$RUN -m fundamentals.iterative_mpc.demo --gif --out "$OUT"
$RUN -m fundamentals.iterative_mpc.demo --plant mujoco --name 00_demo_mujoco --out "$OUT"
ls -la "$OUT"
echo "[iterative_mpc] done"
