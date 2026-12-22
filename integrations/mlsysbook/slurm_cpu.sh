#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --job-name=mlsysbook_cpu
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#
# CPU part of the mlsysbook lesson: TinyTorch (the book's framework, MIT) and MLSys·im (Apache-2.0) on one node.
# Guide: integrations/mlsysbook/README.md. Submit from the repository root:
#
#   tools/submit.sh integrations/mlsysbook/slurm_cpu.sh
#
# Steps:
#   1 TinyTorch cross-checks and the latency of a policy MLP on one CPU thread (tinytorch_checks.py), alone on the node
#   2 `tito dev export --all`: the 20 module sources become the tinytorch package (in the copy, not in the submodule)
#   3 the TinyTorch test suite without e2e and milestones (`make test` of tinytorch/Makefile), all cores
#   4 the milestone smoke tests, then the slow milestone runs (`pytest tests/milestones -m slow`)
#   5 the MLSys·im test suite
#   6 results/tinytorch_suite.json from the JUnit files
#
# Variables:
#   MLSYSBOOK_ROOT  default $IMV_DATA/mlsysbook (environment from integrations/mlsysbook/install_env.sh)
#   OUT             results folder. Default integrations/mlsysbook/results
#   SLOW            1 (default): run the slow milestone tests. 0: skip them
# pytest gets a node-local --basetemp: two TinyTorch tests check POSIX directory permissions, and file systems
# with ACLs ignore chmod for the owner.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual}
ROOT=${MLSYSBOOK_ROOT:-$IMV_DATA/mlsysbook}
PY=$ROOT/venv/bin/python
OUT=${OUT:-$REPO/integrations/mlsysbook/results}
SLOW=${SLOW:-1}
RUN=$ROOT/runs/$JOB
TT=$ROOT/src/tinytorch
export PYTHONNOUSERSITE=1
export CS249R_COMMIT=$(git -C third_party/cs249r_book rev-parse HEAD)
export PATH=$ROOT/venv/bin:$PATH
[[ -x $PY ]] || { echo "[mlsysbook] $PY is missing. Run integrations/mlsysbook/install_env.sh first." >&2; exit 2; }
mkdir -p "$RUN/code/integrations" "$OUT"
cp -r integrations/mlsysbook "$RUN/code/integrations/"
rm -rf "$RUN/code/integrations/mlsysbook/results"
export PYTHONPATH=$RUN/code
ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk 'END {print $NF}') || true
export IMV_NODE_ALIAS=${ALIAS:-node-unknown}
NCPU=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
WORKERS=$(( NCPU > 64 ? 64 : NCPU ))
BASE=$(mktemp -d /tmp/mlsysbook_${JOB}.XXXX)
trap 'rm -rf "$BASE"' EXIT
echo "[mlsysbook] job $JOB on $IMV_NODE_ALIAS, $NCPU CPUs ($(lscpu | sed -n 's/^Model name: *//p')), commit $CS249R_COMMIT"
vmstat -t 5 > "$RUN/vmstat.log" &
VMS=$!
"$PY" -m pip freeze > "$RUN/venv_freeze.txt" 2>/dev/null

echo "[mlsysbook] step 1: TinyTorch cross-checks and CPU latency"
(cd "$TT" && "$PY" -m tito.main dev export --all > "$RUN/export_pre.log" 2>&1) || echo "[mlsysbook] export before step 1 failed"
"$PY" -m integrations.mlsysbook.tinytorch_checks --out "$OUT/tinytorch_checks.json" 2>&1 | grep -E "^\[|Error"

echo "[mlsysbook] step 2: tito dev export --all"
START=$(date +%s)
(cd "$TT" && "$PY" -m tito.main dev export --all > "$RUN/export.log" 2>&1)
EXPORT_STATUS=$?
EXPORT_S=$(( $(date +%s) - START ))
echo "[mlsysbook] export status $EXPORT_STATUS in $EXPORT_S s"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[mlsysbook] step 3: TinyTorch tests with $WORKERS workers"
(cd "$TT" && "$PY" -m pytest tests/ --ignore=tests/e2e --ignore=tests/milestones -q -n "$WORKERS" \
    -p no:cacheprovider --basetemp="$BASE/unit" --junitxml="$RUN/unit.xml" > "$RUN/unit.log" 2>&1)
tail -n 3 "$RUN/unit.log"

echo "[mlsysbook] step 4: milestones"
(cd "$TT" && "$PY" -m pytest tests/milestones/test_milestones_smoke.py -q -p no:cacheprovider \
    --basetemp="$BASE/smoke" --junitxml="$RUN/smoke.xml" > "$RUN/smoke.log" 2>&1)
tail -n 1 "$RUN/smoke.log"
if [[ $SLOW == 1 ]]; then
  # The milestone timeouts assume a laptop with multithreaded BLAS: give each of the 8 workers its share of cores.
  export OMP_NUM_THREADS=$(( NCPU / 8 > 0 ? NCPU / 8 : 1 )) OPENBLAS_NUM_THREADS=$(( NCPU / 8 > 0 ? NCPU / 8 : 1 ))
  (cd "$TT" && "$PY" -m pytest tests/milestones -m slow -v -n 8 -p no:cacheprovider -o addopts="" \
      --basetemp="$BASE/slow" --junitxml="$RUN/slow.xml" > "$RUN/slow.log" 2>&1)
  grep -E "PASSED|FAILED|ERROR|SKIPPED" "$RUN/slow.log" | sed 's/^/  /' | tail -n 40
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "[mlsysbook] step 5: MLSys·im tests"
(cd "$ROOT/src/mlsysim" && "$PY" -m pytest tests -q -n "$WORKERS" -p no:cacheprovider --basetemp="$BASE/mlsysim" \
    --junitxml="$RUN/mlsysim.xml" > "$RUN/mlsysim.log" 2>&1)
tail -n 2 "$RUN/mlsysim.log"

echo "[mlsysbook] step 6: report"
"$PY" -m integrations.mlsysbook.suite_report --out "$OUT/tinytorch_suite.json" \
    --extra "workers=$WORKERS" --extra "cpus=$NCPU" --extra "export_status=$EXPORT_STATUS" \
    --extra "export_seconds=$EXPORT_S" --extra "tinytorch_version=$(sed -n 's/^version *= *"\(.*\)"/\1/p' "$TT/pyproject.toml")" \
    --extra "mlsysim_version=$(sed -n 's/^version *= *"\(.*\)"/\1/p' "$ROOT/src/mlsysim/pyproject.toml")" \
    unit="$RUN/unit.xml" milestones_smoke="$RUN/smoke.xml" milestones_slow="$RUN/slow.xml" mlsysim="$RUN/mlsysim.xml"
kill "$VMS" 2>/dev/null
echo "[mlsysbook] done; logs in $RUN"
