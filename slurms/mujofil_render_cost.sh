#!/bin/bash
#SBATCH --time=0-00:20:00
#SBATCH --nodes=1
# imv-gpu: default  # any GPU of the class; one copy on each GPU of the node
#SBATCH --job-name=mujofil_render_cost
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The cost of one mujoco.Renderer frame of the X2 course (integrations/mujofil/render_cost.py): shadows, shadow-map
# size, multisampling. One copy runs on each GPU of the node at the same time. MUJOCO_EGL_DEVICE_ID comes from
# integrations/mujofil/egl_devices.py (EGL index of the GPU, matched by PCI address). Submit from the repository root:
#
#   tools/submit.sh slurms/mujofil_render_cost.sh
#   tools/submit.sh --constraint=L40S slurms/mujofil_render_cost.sh
#
# Output: integrations/mujofil/results/render_cost_TAG.json (GPU 0) and render_cost_TAG_gpuG.json (other GPUs).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
M=${MUJOFIL_ROOT:-$IMV_DATA/mujofil}
PY=$M/venv/bin/python
OUT=$REPO/integrations/mujofil/results
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl OMP_NUM_THREADS=1
unset PYTHONPATH
TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr 'A-Z' 'a-z' | grep -oE 'h200|h100|a100|l40s|rtx|a6000|v100' | head -1)
TAG=${TAG:-gpu}
G=$(nvidia-smi -L | wc -l)
for ((g = 0; g < G; g++)); do
  name=render_cost_$TAG
  [[ $g -gt 0 ]] && name=${name}_gpu$g
  CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$("$PY" -m integrations.mujofil.egl_devices --gpu $g) \
    "$PY" -m integrations.mujofil.render_cost --out "$OUT/$name.json" \
    > "logs/render_cost_${SLURM_JOB_ID:-local}_gpu$g.log" 2>&1 &
done
wait
grep -h "course'" logs/render_cost_${SLURM_JOB_ID:-local}_gpu*.log
