#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
# GPU: bfloat16 and 48 GB
#SBATCH --job-name=r2s_tokengs
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Add TokenGS++ to a finished splat race (real2sim2real/experiments/splat_race.py):
#
#   sbatch --export=ALL,RACE=FOLDER,TOKENGS_PYTHON=PYTHON,TOKENGS_WEIGHTS=FILE real2sim2real/slurms/r2s_tokengs.sh
#
# TOKENGS_PYTHON: an environment with the packages of third_party/TokenGS (PyTorch 2.7, gsplat 1.5.3).
# TOKENGS_WEIGHTS: checkpoints_tokengspp/tokengspp_8v_512_l2lpips.safetensors from jiaweir/tokengs on the Hugging Face Hub.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
: "${RACE:?}" "${TOKENGS_PYTHON:?}" "${TOKENGS_WEIGHTS:?}"
export PYTHONPATH=$PWD:$PWD/third_party/TokenGS PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FAILED=0
CUDA_VISIBLE_DEVICES=0 "$TOKENGS_PYTHON" -W ignore -m real2sim2real.experiments.splat_race tokengs "$RACE" > "$RACE/tokengs.log" 2>&1 & A=$!
CUDA_VISIBLE_DEVICES=1 "$TOKENGS_PYTHON" -W ignore -m real2sim2real.experiments.splat_race tokengs_raw "$RACE" > "$RACE/tokengs_raw.log" 2>&1 & B=$!
wait $A || FAILED=1; wait $B || FAILED=1
tail -n 8 "$RACE"/tokengs*.log
PYTHONPATH=$PWD HF_HUB_OFFLINE=1 HF_HOME=$IMV_DATA/anysplat/hf_home TORCH_HOME=$IMV_DATA/anysplat/torch_home MKL_THREADING_LAYER=GNU \
  "$IMV_DATA/anysplat/venv/bin/python" -W ignore -m real2sim2real.experiments.splat_race score "$RACE" | grep psnr
exit $FAILED
