#!/bin/bash
#SBATCH --time=0-00:40:00
#SBATCH --nodes=1
#SBATCH --job-name=mppi_accelerator
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#
# MPPI lesson (fundamentals/mppi/README.md) on a GPU node: what does an accelerator change?
#   1. the time of one cycle with the JAX engine on the GPU, for 100 to 100 000 samples
#      -> entry E6_timing_gpu in fundamentals/mppi/figures/mppi_results.json, and figures/06_timing.png again
#   2. the notebook fundamentals/mppi/mppi_path_tracking.ipynb, top to bottom, in an empty folder.
#      The notebook finds the GPU by itself. This is the path that a cloud notebook with a GPU takes.
# Run slurms/mppi_lesson.sh first: step 1 adds one entry to its results file. Submit from the repository root:
#
#   sbatch slurms/mppi_accelerator.sh
#
# Variables:
#   VENV   the uv environment with a CUDA build of JAX, outside the repository. Default $IMV_DATA/mppi/venv
#   QUICK  1 runs the notebook in the reduced mode. Default 0.
#   RUNS   folder for the executed notebook. Default $IMV_DATA/mppi/runs
#
# Install the environment once, on a login node (it needs the network), from the repository root:
#   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}   # the folder for large data
#   V=$IMV_DATA/mppi/venv
#   pixi exec uv venv --python 3.12 $V
#   pixi exec uv pip install --python $V/bin/python 'jax[cuda12]' numpy scipy matplotlib pillow cvxpy osqp clarabel \
#       nbclient nbformat ipykernel pytest

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
VENV=${VENV:-$IMV_DATA/mppi/venv}
QUICK=${QUICK:-0}
RUNS=${RUNS:-$IMV_DATA/mppi/runs}
JOB=${SLURM_JOB_ID:-local}
PY="$VENV/bin/python"
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_mppi_accelerator
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$REPO"
HOST_LABEL=${IMV_NODE_ALIAS:-}
HOST_LABEL=${HOST_LABEL:-node}

echo "[mppi_accelerator] job $JOB"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" -c "import jax; print('[mppi_accelerator] JAX', jax.__version__, jax.devices())"

echo "[mppi_accelerator] 1. the time of one cycle on the GPU"
"$PY" -m fundamentals.mppi.experiments --timing-key gpu --host "$HOST_LABEL"

RUN_DIR=$RUNS/notebook_gpu_$JOB
echo "[mppi_accelerator] 2. notebook -> $RUN_DIR"
mkdir -p "$RUN_DIR"
cp fundamentals/mppi/mppi_path_tracking.ipynb "$RUN_DIR/"
SECONDS=0
(
  cd "$RUN_DIR"
  env -u PYTHONPATH MPPI_QUICK="$QUICK" MPPI_WORKERS="${SLURM_CPUS_PER_TASK:-8}" MPPI_HOST="$HOST_LABEL" \
    "$VENV/bin/jupyter-execute" --timeout 3600 --output mppi_path_tracking.run.ipynb mppi_path_tracking.ipynb
)
echo "[mppi_accelerator] notebook: $SECONDS s"
"$PY" - "$RUN_DIR/mppi_out/mppi_results.json" <<'PYTHON'
import json
import sys

results = json.load(open(sys.argv[1]))
print("[mppi_accelerator] device of the notebook run:", results["meta"].get("device"))
for name, rows in results["E6_timing"]["engines"].items():
    print("[mppi_accelerator]", name, [(row["samples"], round(row["cycle_ms_median"], 2)) for row in rows])
PYTHON
echo "[mppi_accelerator] done"
