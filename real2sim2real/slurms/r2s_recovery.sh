#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --job-name=r2s_recovery
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Failure recovery (real2sim2real/recovery/README.md), on the cores of one CPU node.
#
#   sbatch real2sim2real/slurms/r2s_recovery.sh
#   sbatch --export=ALL,STAGES="upstream",UPSTREAM_ARGS="--fresh 0" real2sim2real/slurms/r2s_recovery.sh
#
# Stages: bench (our OpenArm picks), upstream (the seven suites of NVlabs/Recova).
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export MUJOCO_GL=egl PYTHONPATH=$REPO OMP_NUM_THREADS=1
CORES=$(($(nproc --all) / 2))  # physical cores of a node with two threads per core
for stage in ${STAGES:-bench upstream}; do
  echo "[r2s_recovery] stage $stage $(date -Is)"
  case $stage in
    bench) "$IMV_DATA/real2sim2real/envs/core/bin/python" -m real2sim2real.recovery.benchmark --workers "$CORES" \
        --scene "${SCENE:-$IMV_DATA/real2sim2real/scenes/openarm_truth}" ${BENCH_ARGS:-} ;;
    upstream) "$IMV_DATA/real2sim2real/envs/recova/bin/python" -m real2sim2real.recovery.upstream \
        --parallel 7 --workers $((CORES / 7)) ${UPSTREAM_ARGS:-} ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo "[r2s_recovery] done $(date -Is)"
