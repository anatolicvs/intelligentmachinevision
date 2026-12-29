#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
# GPU: one GPU with compute capability 8.0, 8.9 or 9.0 (the build targets of the extension)
#SBATCH --job-name=vipe_upstream
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Run NVIDIA ViPE (third_party/vipe, unchanged) on its sample video assets/examples/DynamicRobot.mp4 in ten
# settings, then collect the outputs. Lesson and results: integrations/vipe/README.md. Submit from the
# repository root:
#
#   sbatch slurms/vipe_upstream.sh
#   sbatch --export=ALL,SETTINGS="base nomask" slurms/vipe_upstream.sh    # some settings only
#
# Settings (integrations/vipe/upstream_run.py): base, nomask, robotmask, noprior, fixedK, base_rev, nomask_rev,
# robotmask_rev (pose_only pipeline), dense and dense_robotmask (default pipeline, permissive depth weights only).
#
# Variables:
#   SETTINGS   names of the settings. Default: all.
#   VIPE       data folder. Default $IMV_DATA/vipe
#   SRC        copy of the pinned commit with run.py. Default $VIPE/src
#   PY         Python of the uv environment. Default $VIPE/venv/bin/python
#   RUN        output folder. Default $VIPE/runs/<job id>
#   EARLIER_RUNS  output folders of earlier jobs to merge into the results file (later folders win)
# Outputs: $RUN/<setting>/{pose,intrinsics,vipe,depth,mask}/, $RUN/<setting>/run.json and run.log,
#          $RUN/gpu.txt, and integrations/vipe/results/upstream_vipe.json.
#
# Install once, on a login node (it needs the network), from the repository root. No conda: pixi gives the CUDA
# 12.8 compiler and the libraries of upstream envs/cu128.yml, uv gives the Python environment of upstream uv.lock.
#   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}   # the folder for large data
#   VIPE=$IMV_DATA/vipe; mkdir -p $VIPE/src $VIPE/toolenv
#   git -C third_party/vipe archive --format=tar HEAD | tar -x -C $VIPE/src     # the submodule stays clean
#   cp integrations/vipe/toolenv.pixi.toml $VIPE/toolenv/pixi.toml
#   (cd $VIPE/toolenv && pixi install)
#   (cd $VIPE/toolenv && pixi run bash -c 'cd $0 && UV_PROJECT_ENVIRONMENT=$0/../venv UV_CACHE_DIR=$0/../uv_cache \
#      UV_PYTHON_INSTALL_DIR=$0/../uv_python UV_LINK_MODE=copy CUDA_HOME=$CONDA_PREFIX MAX_JOBS=6 \
#      TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0" uv sync --frozen --python 3.12' $VIPE/src)
#   TORCH_HOME=$VIPE/torch_home HF_HOME=$VIPE/hf_home $VIPE/venv/bin/python -m integrations.vipe.upstream_run \
#      --vipe-src $VIPE/src --out $VIPE/runs/prefetch prefetch                     # permissive weights only
# uv sync also builds the CUDA extension of ViPE.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}

VIPE=${VIPE:-$IMV_DATA/vipe}
SRC=${SRC:-$VIPE/src}
PY=${PY:-$VIPE/venv/bin/python}
RUN=${RUN:-$VIPE/runs/${SLURM_JOB_ID:-local}}
SETTINGS=${SETTINGS:-}
mkdir -p "$RUN"
export TORCH_HOME=$VIPE/torch_home HF_HOME=$VIPE/hf_home PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH=$REPO

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN/gpu.txt"

start=$(date +%s)
if [[ -z $SETTINGS ]]; then
  "$PY" -m integrations.vipe.upstream_run --vipe-src "$SRC" --out "$RUN" all
else
  # shellcheck disable=SC2086
  "$PY" -m integrations.vipe.upstream_run --vipe-src "$SRC" --out "$RUN" one $SETTINGS
fi
code=$?
echo "== upstream runs: exit $code after $(($(date +%s) - start)) s"

# shellcheck disable=SC2086
"$PY" -m integrations.vipe.upstream_summary ${EARLIER_RUNS:-} "$RUN"
exit $code
