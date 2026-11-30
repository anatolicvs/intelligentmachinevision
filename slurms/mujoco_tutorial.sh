#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=mujoco_tutorial
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Run every code cell of the MuJoCo tutorial notebook headless
# (fundamentals/mujoco_basics/run_tutorial.py), then the whole notebook in a real
# Jupyter kernel (run_notebook_jupyter.py), then the lesson tests.
# Everything runs in the pixi environment "pora" of pixi.toml. Submit from the repository root.
#
#   tools/submit.sh slurms/mujoco_tutorial.sh
#   tools/submit.sh --export=ALL,EXTRA_ARGS="--max-cell 60" slurms/mujoco_tutorial.sh
#   tools/submit.sh --partition="$IMV_CPU_PARTITION" --constraint=EPYC --export=ALL,MUJOCO_GL=osmesa slurms/mujoco_tutorial.sh
#
# The third example runs on a CPU node. It reads IMV_CPU_PARTITION: run "source tools/env.sh" in your shell first.
#
# Variables:
#   MUJOCO_GL      egl (default) or osmesa.
#                  egl:    NVIDIA EGL. Needs a GPU node. The GPU class default keeps
#                          the job off V100 nodes, like the other GPU scripts.
#                  osmesa: Mesa software rendering on a CPU node. Needs
#                          OSMESA_PREFIX (see the install block).
#   OSMESA_PREFIX  prefix with lib/libOSMesa.so, for MUJOCO_GL=osmesa. Default
#                  $IMV_DATA/mujoco_tutorial/osmesa/.pixi/envs/default
#   PYTHON         interpreter. Default: the pixi environment "pora"
#                  (mujoco 4.0.1, mediapy 1.2.7, Matplotlib, nbclient, pytest).
#   OUT_ROOT       parent of the run directories. Default
#                  $IMV_DATA/mujoco_tutorial
#   RUN_ID         name of the run directory. Default slurm<job id>_<MUJOCO_GL>.
#   RUN_JUPYTER    1 (default): also run the notebook in a Jupyter kernel. 0: skip.
#   RUN_TESTS      1 (default): also run fundamentals/mujoco_basics/tests. 0: skip.
#   EXTRA_ARGS     more run_tutorial.py options, added last
#
# Install one time on a login node (needs internet), from the repository root:
#   source tools/env.sh                    # pixi and IMV_DATA from your site file
#   pixi install -e pora --frozen
# Fill the download cache one time (the humanoid model of notebook cell 92):
#   pixi run --frozen -e pora python fundamentals/mujoco_basics/run_tutorial.py --prefetch
# For MUJOCO_GL=osmesa only. Mesa 25.1 removed OSMesa, thus pin mesalib 24:
#   mkdir -p $IMV_DATA/mujoco_tutorial/osmesa
#   cd $IMV_DATA/mujoco_tutorial/osmesa
#   pixi init . && pixi add "mesalib=24.3"
#
# Output: $OUT_ROOT/$RUN_ID/ with report.json (status, time and error of each
# cell), gallery.md and media/ (PNG and MP4 files).

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"
PYTHON=${PYTHON:-$REPO/.pixi/envs/pora/bin/python}
[[ -x $PYTHON ]] || {
    echo "[mujoco_tutorial] $PYTHON is missing. Run the install block in this file." >&2
    exit 2; }

export MUJOCO_GL=${MUJOCO_GL:-egl}
OSMESA_PREFIX=${OSMESA_PREFIX:-$IMV_DATA/mujoco_tutorial/osmesa/.pixi/envs/default}
OUT_ROOT=${OUT_ROOT:-$IMV_DATA/mujoco_tutorial}
RUN_ID=${RUN_ID:-slurm${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}_$MUJOCO_GL}
RUN_JUPYTER=${RUN_JUPYTER:-1}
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

if [[ $RUN_JUPYTER == 1 ]]; then
    # The pora environment holds the kernel: put its bin/ first, so Jupyter starts the same Python.
    PATH=$(dirname "$PYTHON"):$PATH "$PYTHON" fundamentals/mujoco_basics/run_notebook_jupyter.py \
        --out "$OUT_ROOT/$RUN_ID/jupyter" || STATUS=1
    echo "[mujoco_tutorial] jupyter: status $STATUS after $SECONDS s"
fi

if [[ $RUN_TESTS == 1 ]]; then
    "$PYTHON" -m pytest -q fundamentals/mujoco_basics/tests || STATUS=1
fi
echo "[mujoco_tutorial] done: exit $STATUS, $SECONDS s, $OUT_ROOT/$RUN_ID"
exit $STATUS
