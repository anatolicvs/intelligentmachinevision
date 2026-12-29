#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --job-name=mlsysbook_followup
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#
# After the GPU job: copy the measured numbers into the notebooks and the README, then check everything.
# Submit with a dependency on the GPU job, from the repository root:
#
#   sbatch --dependency=afterok:GPUJOB --kill-on-invalid-dep=yes integrations/mlsysbook/slurm_followup.sh
#
# Steps: 1 notebook_constants --write, 2 report.py (README tables), 3 the tests of this folder,
# 4 interactive_math/check.py --drag --wasm on interactive_math/mlsys/ (needs the interactive_math environment
# and the headless Chrome of the checks). The log of step 4 goes to $MLSYSBOOK_ROOT/runs/<job>/checks.log.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual}
ROOT=${MLSYSBOOK_ROOT:-$IMV_DATA/mlsysbook}
PY=$ROOT/venv/bin/python
IM=${IMV_DATA}/interactive_math
RUN=$ROOT/runs/$JOB
mkdir -p "$RUN"
export PYTHONNOUSERSITE=1

echo "[followup] step 1: notebook numbers"
"$PY" -m integrations.mlsysbook.notebook_constants --write
echo "[followup] step 2: README tables"
"$PY" -m integrations.mlsysbook.report
echo "[followup] step 3: tests"
"$PY" -m pytest integrations/mlsysbook/tests -q -p no:cacheprovider 2>&1 | tail -n 3
echo "[followup] step 4: notebook checks"
"$IM/venv/bin/python" interactive_math/check.py --drag --wasm interactive_math/mlsys/ > "$RUN/checks.log" 2>&1
echo "[followup] checks exit status $?: $(grep -c '^PASS' "$RUN/checks.log") PASS, $(grep -c '^FAIL' "$RUN/checks.log") FAIL"
grep '^FAIL' "$RUN/checks.log" | cut -c1-200
"$PY" -m integrations.mlsysbook.notebook_constants --check | tail -n 8
echo "[followup] done; log $RUN/checks.log"
