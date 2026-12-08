#!/bin/bash
#SBATCH --time=0-00:30:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200); the scale stage uses each GPU of the node
#SBATCH --job-name=serving_reliability
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Serving reliability, GPU run: serve the SO-101 vision policy that slurms/playground_rl.sh trained, and measure
# latency, throughput, recovery from a crash and from a hang, replica scale and failover.
# Guide: integrations/serving_reliability/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/serving_reliability.sh
#   tools/submit.sh --export=ALL,QUICK=1 slurms/serving_reliability.sh        # smoke test, 2 minutes
#   tools/submit.sh --export=ALL,STAGES=startup,parity,fault slurms/serving_reliability.sh
#
# Variables:
#   CHECKPOINT   rsl_rl checkpoint of SO101PickCubeVision.
#                Default $LOG_ROOT/SO101PickCubeVision/seed0_25764967/model_2999.pt, LOG_ROOT default $HOME/rslrl_logs
#   WEIGHTS      exported actor (.npz). Default $IMV_DATA/serving_reliability/so101_vision_actor.npz
#   OUT          results file. Default integrations/serving_reliability/results/policy_gpu.json
#   STAGES       default startup,parity,sweep,fault,scale,failover
#   REPLICAS     replica counts of the scale stage. Default 1,2,4 (counts above the number of GPUs are left out)
#   QUICK        1: short stages. Default 0
#
# Steps: 1 unit tests (CPU), 2 export the actor and compare it with rsl_rl, 3 the measurement stages.
# The faults are signals to the job's own server process (SIGKILL, SIGSTOP). The job never touches another job.
# Outputs: OUT, OUT without .json + _fault_requests.json and _failover_requests.json.
# Server logs: $IMV_LOGS/serving_reliability_<job>/ (default logs/).
#
# The Python environment is the MuJoCo Playground one (PyTorch with CUDA). Install: see slurms/playground_rl.sh.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual}
LOG_ROOT=${LOG_ROOT:-$HOME/rslrl_logs}
CHECKPOINT=${CHECKPOINT:-$LOG_ROOT/SO101PickCubeVision/seed0_25764967/model_2999.pt}
WEIGHTS=${WEIGHTS:-$IMV_DATA/serving_reliability/so101_vision_actor.npz}
OUT=${OUT:-$REPO/integrations/serving_reliability/results/policy_gpu.json}
STAGES=${STAGES:-startup,parity,sweep,fault,scale,failover}
REPLICAS=${REPLICAS:-1,2,4}
QUICK=${QUICK:-0}
LOG_DIR=${IMV_LOGS:-$REPO/logs}/serving_reliability_$JOB
PY=$REPO/third_party/mujoco_playground/.venv/bin/python
export PYTHONNOUSERSITE=1
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost

[[ -x $PY ]] || { echo "[serving_reliability] $PY is missing. See the install block of slurms/playground_rl.sh." >&2; exit 2; }
mkdir -p "$LOG_DIR" "$(dirname "$WEIGHTS")" "$(dirname "$OUT")"
# The results file holds a pseudonym of the node, never its name.
ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk '{print $2}') || true
export IMV_NODE_ALIAS=${ALIAS:-node-unknown}
echo "[serving_reliability] job $JOB on $IMV_NODE_ALIAS, $(nproc) CPUs"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || { echo "no GPU" >&2; exit 2; }

echo "[serving_reliability] step 1: unit tests"
pixi run --frozen -e pora python -m pytest integrations/serving_reliability/tests -q 2>&1 | tail -n 5

echo "[serving_reliability] step 2: export the actor"
if [[ -f $CHECKPOINT ]]; then
    "$PY" -m integrations.serving_reliability.export_weights --checkpoint "$CHECKPOINT" --out "$WEIGHTS" \
        2>&1 | grep -E "max_abs_diff|export" || exit 3
elif [[ ! -f $WEIGHTS ]]; then
    echo "[serving_reliability] no checkpoint ($CHECKPOINT) and no weights ($WEIGHTS)" >&2; exit 2
fi

echo "[serving_reliability] step 3: measurement stages: $STAGES"
ARGS=(--profile policy --backend torch --device cuda --weights "$WEIGHTS" --out "$OUT" --log-dir "$LOG_DIR"
      --stages "$STAGES" --replicas "$REPLICAS" --label policy_gpu)
[[ $QUICK == 1 ]] && ARGS+=(--quick)
"$PY" -m integrations.serving_reliability.experiment "${ARGS[@]}"
STATUS=$?
echo "[serving_reliability] experiment exit code $STATUS; results $OUT"
exit $STATUS
