#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --job-name=mobile_robotics
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Course part mobile_robotics/ (Freiburg "Introduction to Mobile Robotics" SS23), headless on one CPU node:
# the tests of each lesson against our solutions, then run.py of each lesson (figures, results.json).
# Course map: mobile_robotics/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/mobile_robotics.sh                                   # all lessons
#   tools/submit.sh --export=ALL,SHEETS="10 11" slurms/mobile_robotics.sh       # some lessons, by number
#   tools/submit.sh --export=ALL,QUICK=1 slurms/mobile_robotics.sh              # run.py --quick where a lesson has it
#
# Variables:
#   SHEETS    lesson numbers (sheets 00-11, lectures 15 and 16). Default: all lesson folders.
#   QUICK     1 passes --quick to each run.py that accepts it. Default 0.
#   WORKERS   parallel processes for a run.py that accepts --workers. Default SLURM_CPUS_PER_TASK.
# Outputs: mobile_robotics/STATUS_solution.md; mobile_robotics/<lesson>/figures/{*.png, results.json}

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
QUICK=${QUICK:-0}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_mobile_robotics
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd "$REPO"
echo "[mobile_robotics] host $(hostname), job ${SLURM_JOB_ID:-local}, workers $WORKERS, quick $QUICK"

if [[ -z "${SHEETS:-}" ]]; then
    SHEETS=$(ls -d mobile_robotics/sheet[0-9][0-9]_* mobile_robotics/lecture[0-9][0-9]_* 2>/dev/null \
             | sed -E 's#.*/(sheet|lecture)([0-9][0-9])_.*#\2#' | sort -u | tr '\n' ' ')
fi
echo "[mobile_robotics] lessons: $SHEETS"

status=0
for n in $SHEETS; do
    pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet "$n" || status=1
    for dir in mobile_robotics/sheet"$n"_* mobile_robotics/lecture"$n"_*; do
        [[ -f "$dir/run.py" ]] || continue
        args=()
        help=$(pixi run --frozen -e pora python "$dir/run.py" --help 2>/dev/null || true)
        [[ "$QUICK" == "1" && "$help" == *"--quick"* ]] && args+=(--quick)
        [[ "$help" == *"--workers"* ]] && args+=(--workers "$WORKERS")
        echo "[mobile_robotics] $dir/run.py ${args[*]:-}"
        pixi run --frozen -e pora python "$dir/run.py" "${args[@]}" || status=1
    done
done
echo "[mobile_robotics] done, status $status"
exit $status
