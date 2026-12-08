#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --job-name=ergodic_control
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Ergodic control (Sun et al., arXiv 2609.13295), headless: tests, demo, experiments over 10 to 20 seeds (CPU),
# then the six notebooks of third_party/ergodic-control-sandbox, unchanged, with nbclient.
# Lesson: fundamentals/ergodic_control/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/ergodic_control.sh
#   tools/submit.sh --export=ALL,QUICK=1 slurms/ergodic_control.sh     # smoke test: 2 seeds, short runs, no figures
#
# Variables:
#   QUICK      1 runs the smoke test only. Default 0.
#   WORKERS    parallel processes of the experiments. Default SLURM_CPUS_PER_TASK (32).
#   NOTEBOOKS  0 skips the upstream notebooks. Default 1.
#   VENV       the uv environment, outside the repository. Default $IMV_DATA/ergodic/venv
#   RUNS       directory for the executed notebooks. Default $IMV_DATA/ergodic/runs
# Outputs: fundamentals/ergodic_control/figures/{ergodic_results.json, ergodic_results.paths.npz, 0*.png},
#          $RUNS/upstream_<job>/report.json
#
# Install the environment once, on a login node (it needs the network), from the repository root:
#   source tools/env.sh                    # pixi and IMV_DATA from your site file
#   V=$IMV_DATA/ergodic/venv
#   pixi exec uv venv --python 3.12 $V
#   pixi exec uv pip install --python $V/bin/python numpy scipy 'matplotlib<3.11' tqdm plotly pillow requests \
#       jax jaxlie lqrax nbclient nbformat ipykernel pytest mujoco imageio-ffmpeg
#   ln -sf "$($V/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" $V/bin/ffmpeg
# matplotlib 3.11 and a missing ffmpeg each break one upstream notebook (see the lesson, section 11).

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
QUICK=${QUICK:-0}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
NOTEBOOKS=${NOTEBOOKS:-1}
VENV=${VENV:-$IMV_DATA/ergodic/venv}
RUNS=${RUNS:-$IMV_DATA/ergodic/runs}
PY="$VENV/bin/python"
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_ergodic_control
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd "$REPO"
echo "[ergodic_control] host $(hostname), job ${SLURM_JOB_ID:-local}, workers $WORKERS, quick $QUICK, python $PY"
"$PY" -m pytest -q -p no:cacheprovider fundamentals/ergodic_control
"$PY" -m fundamentals.ergodic_control.demo
if [[ "$QUICK" == "1" ]]; then
    "$PY" -m fundamentals.ergodic_control.experiments --workers "$WORKERS" --quick
else
    "$PY" -m fundamentals.ergodic_control.experiments --workers "$WORKERS"
fi
if [[ "$NOTEBOOKS" == "1" ]]; then
    unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
    "$PY" -m fundamentals.ergodic_control.verify_upstream --strict --out "$RUNS/upstream_${SLURM_JOB_ID:-local}"
fi
echo "[ergodic_control] done"
