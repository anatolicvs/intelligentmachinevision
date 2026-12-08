#!/bin/bash
#SBATCH --time=0-00:30:00
#SBATCH --nodes=1
#SBATCH --job-name=serving_reliability_cpu
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Serving reliability, CPU run: the pipeline of slurms/serving_reliability.sh without a GPU. The same server,
# load generator, monitor and supervisor; the model runs with PyTorch on the CPU, one thread for each replica.
# Use it when no GPU node is free, and as the CPU baseline next to the GPU numbers.
# Guide: integrations/serving_reliability/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/serving_reliability_cpu.sh
#   tools/submit.sh --export=ALL,QUICK=1 slurms/serving_reliability_cpu.sh
#
# Variables: WEIGHTS, OUT (default .../results/policy_cpu.json), STAGES, REPLICAS, QUICK as in
# slurms/serving_reliability.sh. BACKEND: torch (default) or numpy (no PyTorch, runs in the pora environment).
# The weights file must exist: the GPU script writes it, or run export_weights.py one time (README, Quickstart).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual}
WEIGHTS=${WEIGHTS:-$IMV_DATA/serving_reliability/so101_vision_actor.npz}
OUT=${OUT:-$REPO/integrations/serving_reliability/results/policy_cpu.json}
STAGES=${STAGES:-startup,parity,sweep,fault,scale,failover}
REPLICAS=${REPLICAS:-1,2,4}
QUICK=${QUICK:-0}
BACKEND=${BACKEND:-torch}
LOG_DIR=${IMV_LOGS:-$REPO/logs}/serving_reliability_$JOB
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one thread for each replica: replicas share the node
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost

if [[ $BACKEND == torch ]]; then
    PY=$REPO/third_party/mujoco_playground/.venv/bin/python
else
    PY=$REPO/.pixi/envs/pora/bin/python
fi
[[ -x $PY ]] || { echo "[serving_reliability_cpu] $PY is missing" >&2; exit 2; }
[[ -f $WEIGHTS ]] || { echo "[serving_reliability_cpu] weights are missing: $WEIGHTS" >&2; exit 2; }
mkdir -p "$LOG_DIR" "$(dirname "$OUT")"
ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk '{print $2}') || true
export IMV_NODE_ALIAS=${ALIAS:-node-unknown}
echo "[serving_reliability_cpu] job $JOB on $IMV_NODE_ALIAS, $(nproc) CPUs, backend $BACKEND"

echo "[serving_reliability_cpu] step 1: unit tests"
pixi run --frozen -e pora python -m pytest integrations/serving_reliability/tests -q 2>&1 | tail -n 5

echo "[serving_reliability_cpu] step 2: measurement stages: $STAGES"
ARGS=(--profile policy --backend "$BACKEND" --device cpu --threads 1 --weights "$WEIGHTS" --out "$OUT"
      --log-dir "$LOG_DIR" --stages "$STAGES" --replicas "$REPLICAS" --label policy_cpu)
[[ $QUICK == 1 ]] && ARGS+=(--quick)
"$PY" -m integrations.serving_reliability.experiment "${ARGS[@]}"
STATUS=$?
echo "[serving_reliability_cpu] experiment exit code $STATUS; results $OUT"
exit $STATUS
