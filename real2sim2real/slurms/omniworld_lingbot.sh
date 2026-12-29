#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=omniworld_lingbot
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# poses.lingbot on the 49 OmniWorld-Game sequences (real2sim2real/benchmarks/omniworld/lingbot.py).
# Needs the unpacked data. The report takes the COLMAP rows from real2sim2real/results/omniworld_geometry.json.
# Submit from the repository root: sbatch real2sim2real/slurms/omniworld_lingbot.sh
# Variables: RUN (default $IMV_DATA/omniworld/runs/lingbot), WORKERS (default: two for each GPU). A finished sequence is skipped.
set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO"
RUN=${RUN:-$IMV_DATA/omniworld/runs/lingbot}
export HF_HOME=${HF_HOME:-$IMV_DATA/hf_home} HF_HUB_OFFLINE=1
PY=$IMV_DATA/real2sim2real/envs/core/bin/python
ngpu=$(nvidia-smi -L | wc -l)
nvidia-smi --query-gpu=index,name,memory.total --format=csv
env -u PYTHONPATH "$PY" -m real2sim2real.benchmarks.omniworld.lingbot run --out "$RUN" --workers "${WORKERS:-$((2 * ngpu))}" --gpus "$ngpu"
env -u PYTHONPATH "$PY" -m real2sim2real.benchmarks.omniworld.lingbot report --out "$RUN"
