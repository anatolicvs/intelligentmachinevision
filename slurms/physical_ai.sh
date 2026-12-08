#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
#SBATCH --job-name=physical_ai
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Course part physical_ai/ (the NVIDIA Physical AI learning paths, rebuilt with open tools), headless on one CPU
# node. First the tests of the frame (physical_ai/tests). Then for each lesson: the tests against our solutions
# (strict: every resource must be there), run.py
# (figures, results.json), the audit, the citations, the copy check, and the tests against the scaffold
# (status OPEN with 0 failed). Course map: physical_ai/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/physical_ai.sh                                   # all lessons
#   tools/submit.sh --export=ALL,LESSONS="04 05" slurms/physical_ai.sh      # some lessons, by number
#   tools/submit.sh --export=ALL,QUICK=1 slurms/physical_ai.sh              # without slow tests, run.py --quick
#
# Variables:
#   LESSONS   lesson numbers. Default: every lesson folder.
#   QUICK     1: check.py run --quick and run.py --quick (writes figures/quick/). Default 0.
#   STRICT    1 (default): a missing resource fails a test. 0: it skips the test.
#   WARMUP    1 (default): one untimed quick test pass per lesson first. Warp compiles its CPU kernels once
#             for each CPU model, so the timed pass and the budget check see a warm kernel cache.
# The tests see no GPU (CUDA_VISIBLE_DEVICES=""). The gpu tests run in slurms/physical_ai_gpu.sh.
# Outputs: physical_ai/<lesson>/figures/{*.png, *.gif, results.json}; the counts of each lesson in the log.

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
QUICK=${QUICK:-0}
STRICT=${STRICT:-1}
WARMUP=${WARMUP:-1}
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=""
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_physical_ai
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd "$REPO"
echo "[physical_ai] job ${SLURM_JOB_ID:-local}, quick $QUICK, strict $STRICT, warm-up $WARMUP"
echo "[physical_ai] pixi $(pixi --version), CPU $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"

if [[ -z "${LESSONS:-}" ]]; then
    LESSONS=$(ls -d physical_ai/lesson[0-9][0-9]_* 2>/dev/null | sed -E 's#.*/lesson([0-9][0-9])_.*#\1#' \
              | sort -u | tr '\n' ' ')
fi
echo "[physical_ai] lessons: $LESSONS"

check=(pixi run --frozen -e pora python physical_ai/check.py)
run_args=()
[[ "$QUICK" == "1" ]] && run_args+=(--quick)
strict_args=()
[[ "$STRICT" == "1" ]] && strict_args+=(--strict)

status=0
echo "[physical_ai] frame tests (physical_ai/tests)"
pixi run --frozen -e pora python -m pytest -q -p no:cacheprovider physical_ai/tests || status=1
for n in $LESSONS; do
    echo "[physical_ai] lesson $n"
    if [[ "$WARMUP" == "1" ]]; then
        "${check[@]}" run --solution --quick --lesson "$n" >/dev/null 2>&1 || true
    fi
    "${check[@]}" run --solution ${strict_args[@]+"${strict_args[@]}"} ${run_args[@]+"${run_args[@]}"} --lesson "$n" || status=1
    "${check[@]}" figures ${run_args[@]+"${run_args[@]}"} --lesson "$n" || status=1
    if [[ "$QUICK" != "1" ]]; then
        "${check[@]}" audit --lesson "$n" || status=1
    fi
    "${check[@]}" cite ${strict_args[@]+"${strict_args[@]}"} --lesson "$n" || status=1
    "${check[@]}" copycheck ${strict_args[@]+"${strict_args[@]}"} --lesson "$n" || status=1
    "${check[@]}" run ${run_args[@]+"${run_args[@]}"} --lesson "$n" || status=1
done
echo "[physical_ai] done, status $status"
exit $status
