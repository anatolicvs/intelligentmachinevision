#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxgpu
#SBATCH --constraint="A100|L40S|H100|H200"
#SBATCH --job-name=mujoco_tutorial
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Run every code cell of the MuJoCo tutorial notebook headless
# (fundamentals/mujoco_basics/run_tutorial.py), then run the lesson tests.
# Submit from the repository root.
#
#   sbatch slurms/mujoco_tutorial.sh
#   sbatch --export=ALL,EXTRA_ARGS="--max-cell 60" slurms/mujoco_tutorial.sh
#   sbatch --partition=maxcpu --constraint=EPYC --export=ALL,MUJOCO_GL=osmesa slurms/mujoco_tutorial.sh
#
# Variables:
#   MUJOCO_GL      egl (default) or osmesa.
#                  egl:    NVIDIA EGL. Needs a GPU node. The constraint keeps
#                          the job off V100 nodes, like the other GPU scripts.
#                  osmesa: Mesa software rendering on a CPU node. Needs
#                          OSMESA_PREFIX (see the install block).
#   OSMESA_PREFIX  prefix with lib/libOSMesa.so, for MUJOCO_GL=osmesa. Default
#                  /data/dust/group/it/crystalsfirst/aytac/mujoco_tutorial/osmesa/.pixi/envs/default
#   PYTHON         interpreter. Default: the venv of third_party/mujoco_playground
#                  (mujoco 4.0.1, mediapy 1.2.7, Matplotlib, pytest).
#   OUT_ROOT       parent of the run directories. Default
#                  /data/dust/group/it/crystalsfirst/aytac/mujoco_tutorial
#   RUN_ID         name of the run directory. Default slurm<job id>_<MUJOCO_GL>.
#   RUN_TESTS      1 (default): also run fundamentals/mujoco_basics/tests. 0: skip.
#   EXTRA_ARGS     more run_tutorial.py options, added last
#
# Install one time on a login node (needs internet), from the repository root:
#   cd third_party/mujoco_playground
#   module load maxwell pixi
#   pixi exec uv sync --extra rl --frozen --managed-python --python 3.12
# Fill the download cache one time (the humanoid model of notebook cell 92):
#   third_party/mujoco_playground/.venv/bin/python fundamentals/mujoco_basics/run_tutorial.py --prefetch
# For MUJOCO_GL=osmesa only. Mesa 25.1 removed OSMesa, thus pin mesalib 24:
#   mkdir -p /data/dust/group/it/crystalsfirst/aytac/mujoco_tutorial/osmesa
#   cd /data/dust/group/it/crystalsfirst/aytac/mujoco_tutorial/osmesa
#   module load maxwell pixi
#   pixi init . && pixi add "mesalib=24.3"
#
# Output: $OUT_ROOT/$RUN_ID/ with report.json (status, time and error of each
# cell), gallery.md and media/ (PNG and MP4 files).

set +u

cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}" || exit 1
REPO=$PWD
PYTHON=${PYTHON:-$REPO/third_party/mujoco_playground/.venv/bin/python}
[[ -x $PYTHON ]] || {
    echo "[mujoco_tutorial] $PYTHON is missing. Run the install block in this file." >&2
    exit 2; }

export MUJOCO_GL=${MUJOCO_GL:-egl}
OSMESA_PREFIX=${OSMESA_PREFIX:-/data/dust/group/it/crystalsfirst/aytac/mujoco_tutorial/osmesa/.pixi/envs/default}
OUT_ROOT=${OUT_ROOT:-/data/dust/group/it/crystalsfirst/aytac/mujoco_tutorial}
RUN_ID=${RUN_ID:-slurm${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}_$MUJOCO_GL}
RUN_TESTS=${RUN_TESTS:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}
read -r -a EXTRA <<< "$EXTRA_ARGS"

set -u

case $MUJOCO_GL in
egl)
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || {
        echo "[mujoco_tutorial] MUJOCO_GL=egl needs a GPU node." >&2
        exit 2; }
    ;;
osmesa)
    [[ -e $OSMESA_PREFIX/lib/libOSMesa.so ]] || {
        echo "[mujoco_tutorial] no $OSMESA_PREFIX/lib/libOSMesa.so. Run the osmesa install block." >&2
        exit 2; }
    # PyOpenGL opens libOSMesa.so by name: the loader searches LD_LIBRARY_PATH.
    export LD_LIBRARY_PATH=$OSMESA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
    ;;
*)
    echo "[mujoco_tutorial] MUJOCO_GL=$MUJOCO_GL is not valid. Use egl or osmesa." >&2
    exit 2
    ;;
esac

echo "[mujoco_tutorial] host=$(hostname) MUJOCO_GL=$MUJOCO_GL python=$PYTHON"
echo "[mujoco_tutorial] run directory: $OUT_ROOT/$RUN_ID"
SECONDS=0
"$PYTHON" fundamentals/mujoco_basics/run_tutorial.py \
    --out-root "$OUT_ROOT" \
    --run-id "$RUN_ID" \
    "${EXTRA[@]}"
STATUS=$?
echo "[mujoco_tutorial] notebook: exit $STATUS after $SECONDS s"

if [[ $RUN_TESTS == 1 ]]; then
    "$PYTHON" -m pytest -q fundamentals/mujoco_basics/tests || STATUS=1
fi
echo "[mujoco_tutorial] done: exit $STATUS, $SECONDS s, $OUT_ROOT/$RUN_ID"
exit $STATUS
