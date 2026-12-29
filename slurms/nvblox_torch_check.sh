#!/bin/bash
#SBATCH --time=0-00:30:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=nvblox_torch_check
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Run the real nvblox (nvblox_torch 0.0.10, CUDA 12) on a GPU node:
#   1. the upstream nvblox_torch unit tests (mapper, queries, ESDF gradients),
#   2. perception/nvblox_torch_check.py: real nvblox vs the NumPy lesson fundamentals/tsdf_mapping.
# Submit from the repository root:
#
#   sbatch slurms/nvblox_torch_check.sh
#
# The wheel has kernels for sm_75 to sm_90, not for the V100 (sm_70): keep to GPUs with compute capability 8.0 or higher.
# The wheel needs glibc 2.34 and GLIBCXX_3.4.29; the nodes of our cluster have both (checked 2026-11-28).
# UV_SKIP_WHEEL_FILENAME_CHECK=1: the upstream wheel says 0.0.10.dev1 inside and 0.0.10 in its file name.
#
# Install one time on a login node (needs internet), from the repository root, into the data folder $IMV_DATA:
#   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}   # the folder for large data
#   D=$IMV_DATA/nvblox_torch
#   curl -L -o $D/nvblox_torch-0.0.10+cu12ubuntu22-py3-none-linux_x86_64.whl \
#     https://github.com/nvidia-isaac/nvblox/releases/download/v0.0.10/nvblox_torch-0.0.10+cu12ubuntu22-py3-none-linux_x86_64.whl
#   pixi exec uv venv --python 3.12 $D/venv
#   UV_SKIP_WHEEL_FILENAME_CHECK=1 UV_CACHE_DIR=$D/uv_cache pixi exec uv pip install --python $D/venv/bin/python "torch==2.9.1" "torchvision==0.24.1" \
#     "numpy<1.27" mujoco scipy matplotlib pytest $D/nvblox_torch-0.0.10+cu12ubuntu22-py3-none-linux_x86_64.whl
#
# Variables:
#   NVBLOX_VENV   the venv. Default $IMV_DATA/nvblox_torch/venv
#   RUN_UPSTREAM  1 (default) runs the upstream unit tests first, 0 skips them

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
NVBLOX_VENV=${NVBLOX_VENV:-$IMV_DATA/nvblox_torch/venv}
RUN_UPSTREAM=${RUN_UPSTREAM:-1}
PY=$NVBLOX_VENV/bin/python
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_nvblox

cd "$REPO"
echo "[nvblox_torch_check] host $(hostname), job ${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PY" -c "import torch, nvblox_torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"

if [[ "$RUN_UPSTREAM" == "1" ]]; then
    T=nvblox_torch.tests
    (cd "${TMPDIR:-/tmp}" && "$PY" -m pytest -q -p no:cacheprovider --pyargs \
        $T.test_mapper_add_frames $T.test_query $T.test_query_esdf $T.test_esdf_gradients \
        $T.test_map_sdf $T.test_mapper_get_tsdf_layer) \
        || echo "[nvblox_torch_check] upstream tests: failures above"
fi

"$PY" perception/nvblox_torch_check.py
echo "[nvblox_torch_check] done"
