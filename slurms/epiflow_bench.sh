#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
# imv-gpu: default  # one count of processes on each GPU of the node, all at the same time
#SBATCH --job-name=epiflow_bench
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# How many EpiFlow training processes should share one GPU (reinforcement_learning/epiflow/bench_gpu.py)?
#   tools/submit.sh slurms/epiflow_bench.sh
# Settings: PROCS (one count for each GPU, ':' between counts, default 6:12:24), WINDOW (seconds, default 60),
#           BATCHES (critic x actor batch, ':' between pairs, default 256x512:1024x2048:4096x8192),
#           MPS_MODES (default "off on": each setting without and with a private CUDA MPS daemon).
# No commas in the values: sbatch --export splits at commas.
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
E=${EPIFLOW_ROOT:-$IMV_DATA/epiflow}
R=$E/bench/${SLURM_JOB_ID:-local}
mkdir -p "$R" || exit 1
PROCS=${PROCS:-6:12:24}
BATCHES=${BATCHES:-256x512:1024x2048:4096x8192}
nvidia-smi --query-gpu=index,name,memory.total --format=csv
echo "[bench] cpus(all)=$(nproc --all) procs=$PROCS batches=$BATCHES"
for M in ${MPS_MODES:-off on}; do
  FLAG=(); [ "$M" = on ] && FLAG=(--mps)
  for B in ${BATCHES//:/ }; do
    env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 "$E/venv_ours/bin/python" -m reinforcement_learning.epiflow.bench_gpu \
      --procs "${PROCS//:/,}" --window "${WINDOW:-60}" --batch "${B/x/,}" --out "$R/bench_${B}_mps_${M}.json" \
      "${FLAG[@]}" | grep -v '^ '
  done
done
echo "[bench] done $(date)"
