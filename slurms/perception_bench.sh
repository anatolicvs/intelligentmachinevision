#!/bin/bash
#SBATCH --time=0-00:15:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=perception_bench
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Speed of perception kernels on one GPU type: interactive_math/evidence/bench_perception.py.
# One process runs on each GPU of the node at the same time. Submit one job for each GPU type, from the repository root:
#
#   sbatch --constraint=L40S slurms/perception_bench.sh
#
# The Python environment needs a PyTorch build with kernels for all GPU types. The tested build is torch 2.4.1+cu124
# (sm_70 for V100 to sm_90 for H100 and H200). Set BENCH_PYTHON to use another environment.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
PY=${BENCH_PYTHON:-${MUJOFIL_ROOT:-$IMV_DATA/mujofil}/venv/bin/python}
BENCH=interactive_math/evidence/bench_perception.py
RAW=$(mktemp -d "${TMPDIR:-/tmp}/perception_bench_XXXXXX")
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
unset PYTHONPATH
G=$(nvidia-smi -L | wc -l)
pids=()
for ((g = 0; g < G; g++)); do
  CUDA_VISIBLE_DEVICES=$g "$PY" "$BENCH" run --out "$RAW/gpu$g.json" &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
if ((fail)); then
  echo "[perception_bench] a process failed" >&2
  exit 1
fi
"$PY" "$BENCH" merge "$RAW"/gpu*.json
