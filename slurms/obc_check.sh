#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --job-name=obc_check
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Murray, "Optimization-Based Control" (OBC), on CPU: the cross-check tests, the measured numbers,
# then a headless run of the downloaded OBC notebooks.
# Lesson: fundamentals/closed_loop/README.md.
# Submit from the repository root:
#
#   tools/submit.sh slurms/obc_check.sh
#   tools/submit.sh --export=ALL,NOTEBOOKS=0 slurms/obc_check.sh     # tests and cross-check only, about 1 minute
#
# Variables:
#   VENV        uv environment with python-control. Default $IMV_DATA/obc/venv.
#   NOTEBOOKS   1 runs the downloaded OBC notebooks with nbclient. 0 skips them. Default 1.
#   OBC_SRC     download folder of the book and its notebooks (not in git). Default $IMV_SOURCES/obc,
#               with IMV_SOURCES default ~/imv_sources.
#   NB_TIMEOUT  seconds for one notebook cell. Default 1800.
# Outputs: fundamentals/closed_loop/figures/{obc_crosscheck.json, obc_0*.png}
#          $OBC_SRC/run_report.json and $OBC_SRC/executed/ (the notebooks with their plots)
# A notebook that fails does not fail the job. The report records its first error.
#
# Install (once, on a login node, from the repository root; python-control is in no pixi environment):
#   source tools/env.sh                    # pixi and IMV_DATA from your site file
#   pixi exec uv venv --python 3.12 $IMV_DATA/obc/venv
#   UV_CACHE_DIR=$IMV_DATA/obc/uv_cache pixi exec uv pip install \
#     --python $IMV_DATA/obc/venv/bin/python \
#     control numpy scipy matplotlib cvxpy pytest nbclient nbformat ipykernel mujoco

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
VENV=${VENV:-$IMV_DATA/obc/venv}
NOTEBOOKS=${NOTEBOOKS:-1}
OBC_SRC=${OBC_SRC:-${IMV_SOURCES:-$HOME/imv_sources}/obc}
NB_TIMEOUT=${NB_TIMEOUT:-1800}
PY=$VENV/bin/python
WORK=$(mktemp -d "${TMPDIR:-/tmp}/obc_check_XXXXXX")
trap 'rm -rf "$WORK"' EXIT
export MPLCONFIGDIR=$WORK/mpl
export JUPYTER_RUNTIME_DIR=$WORK/jupyter_runtime
export IPYTHONDIR=$WORK/ipython
export TMPDIR=$WORK
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

if [[ ! -x "$PY" ]]; then
    echo "[obc_check] $PY is missing. Run the install block at the top of this file." >&2
    exit 1
fi
cd "$REPO"
echo "[obc_check] host $(hostname), job ${SLURM_JOB_ID:-local}, python-control $("$PY" -c 'import control; print(control.__version__)')"

echo "[obc_check] step 1 of 3: tests of the closed-loop lesson (old tests and OBC cross-checks)"
"$PY" -m pytest -q -p no:cacheprovider -rs fundamentals/closed_loop/tests

echo "[obc_check] step 2 of 3: measured numbers and figures"
"$PY" -m fundamentals.closed_loop.obc_crosscheck

if [[ "$NOTEBOOKS" == "1" ]]; then
    echo "[obc_check] step 3 of 3: OBC notebooks from $OBC_SRC"
    "$PY" -m fundamentals.closed_loop.obc_crosscheck --notebooks "$OBC_SRC" --keep "$OBC_SRC/executed" --timeout "$NB_TIMEOUT"
else
    echo "[obc_check] step 3 of 3: skipped (NOTEBOOKS=$NOTEBOOKS)"
fi
echo "[obc_check] done"
