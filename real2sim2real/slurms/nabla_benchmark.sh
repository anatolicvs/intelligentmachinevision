#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=nabla_benchmark
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# MuJoCo C, MuJoCo Warp and NablaEngine on the scenes of the testbed (real2sim2real/benchmarks/nabla/run.py).
# Needs the environment of real2sim2real/envs/nabla.sh and the exported scenes in $IMV_DATA/real2sim2real/scenes.
# Submit from the repository root: NVCC=/path/to/cuda-12.x/bin/nvcc sbatch real2sim2real/slurms/nabla_benchmark.sh
# Variables: NVCC (nvcc of a complete CUDA 12 toolkit, default: the one on PATH), RUN (default $IMV_DATA/real2sim2real/nabla).
set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO"
RUN=${RUN:-$IMV_DATA/real2sim2real/nabla}
export NVCC=${NVCC:-$(command -v nvcc)} DK_CACHE_DIR=${DK_CACHE_DIR:-$IMV_DATA/real2sim2real/nabla_cache}
export WARP_CACHE_PATH=${WARP_CACHE_PATH:-$IMV_DATA/real2sim2real/warp_cache}
mkdir -p "$DK_CACHE_DIR" "$WARP_CACHE_PATH"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
env -u PYTHONPATH "$IMV_DATA/real2sim2real/envs/nabla/bin/python" -m real2sim2real.benchmarks.nabla.run --out "$RUN" --gpus "$(nvidia-smi -L | wc -l)"
