#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=physical_ai_gpu
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The gpu tests of physical_ai/ on one GPU node: for each lesson with tests marked gpu, check.py run --solution
# --strict --gpu (only the gpu tests) and check.py figures --gpu (figures/results_gpu.json). First it prints the
# GPU list and the Warp device list. Course map: physical_ai/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/physical_ai_gpu.sh                               # every lesson with gpu tests
#   tools/submit.sh --export=ALL,LESSONS="00" slurms/physical_ai_gpu.sh     # some lessons, by number
#
# Variables:
#   LESSONS   lesson numbers. Default: the lessons whose tests use the marker gpu.
#   STRICT    1 (default): no GPU, or a missing resource, fails a test.
# The class marker "# imv-gpu: default" lets tools/submit.sh add the partition and the GPU constraint of your
# site file. V100 GPUs (compute capability 7.0) cannot run current PyTorch wheels: keep the class default.

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
STRICT=${STRICT:-1}
export PYTHONNOUSERSITE=1
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_physical_ai_gpu

cd "$REPO"
echo "[physical_ai_gpu] job ${SLURM_JOB_ID:-local}, strict $STRICT, pixi $(pixi --version)"
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv || true
pixi run --frozen -e newton python -c \
    "import warp as wp; wp.config.quiet = True; wp.init(); print('[physical_ai_gpu] Warp', wp.__version__, \
'devices', [(d.alias, d.name) for d in wp.get_devices()])"

if [[ -z "${LESSONS:-}" ]]; then
    LESSONS=$(grep -l "mark.gpu" physical_ai/lesson[0-9][0-9]_*/tests/*.py 2>/dev/null \
              | sed -E 's#.*/lesson([0-9][0-9])_.*#\1#' | sort -u | tr '\n' ' ')
fi
echo "[physical_ai_gpu] lessons: $LESSONS"

check=(pixi run --frozen -e pora python physical_ai/check.py)
strict_args=()
[[ "$STRICT" == "1" ]] && strict_args+=(--strict)

status=0
for n in $LESSONS; do
    echo "[physical_ai_gpu] lesson $n"
    "${check[@]}" run --solution --gpu ${strict_args[@]+"${strict_args[@]}"} --lesson "$n" || status=1
    "${check[@]}" figures --gpu --lesson "$n" || status=1
done
echo "[physical_ai_gpu] done, status $status"
exit $status
