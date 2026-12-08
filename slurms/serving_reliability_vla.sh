#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200); 12 GB of GPU memory for each replica
#SBATCH --job-name=serving_reliability_vla
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Serving reliability, large model: the openpi checkpoint pi05_libero (the one of slurms/vla_libero_eval.sh)
# behind the same server, supervisor, monitor and load generator. One replica for each GPU.
# Guide: integrations/serving_reliability/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/serving_reliability_vla.sh
#   tools/submit.sh --export=ALL,STAGES=startup,parity,sweep slurms/serving_reliability_vla.sh
#
# Variables:
#   OPENPI_ROOT          Default $IMV_DATA/openpi (environment and checkpoints; install: slurms/vla_libero_eval.sh)
#   CONFIG, CHECKPOINT   openpi config name and checkpoint directory. Default pi05_libero
#   OUT                  results file. Default integrations/serving_reliability/results/vla_gpu.json
#   STAGES               default startup,parity,sweep,scale,failover
#   REPLICAS             replica counts of the scale stage. Default 1,2,4
#
# The requests hold synthetic images, so the actions mean nothing. The run measures time, not task success.
# Task success of this checkpoint: vla/libero_eval/README.md.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual}
OPENPI_ROOT=${OPENPI_ROOT:-$IMV_DATA/openpi}
CONFIG=${CONFIG:-pi05_libero}
CHECKPOINT=${CHECKPOINT:-$OPENPI_ROOT/checkpoints/$CONFIG}
OUT=${OUT:-$REPO/integrations/serving_reliability/results/vla_gpu.json}
STAGES=${STAGES:-startup,parity,sweep,scale,failover}
REPLICAS=${REPLICAS:-1,2,4}
LOG_DIR=${IMV_LOGS:-$REPO/logs}/serving_reliability_$JOB
PY=$OPENPI_ROOT/venv/bin/python

[[ -x $PY ]] || { echo "[serving_reliability_vla] $PY is missing. See the install block of slurms/vla_libero_eval.sh." >&2; exit 2; }
[[ -d $CHECKPOINT ]] || { echo "[serving_reliability_vla] checkpoint is missing: $CHECKPOINT" >&2; exit 2; }
mkdir -p "$LOG_DIR" "$(dirname "$OUT")" "$OPENPI_ROOT/cache"
export OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data
export HF_HOME=$OPENPI_ROOT/hf_home
export HF_LEROBOT_HOME=$OPENPI_ROOT/hf_home/lerobot
export XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_openpi
export WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX takes GPU memory as needed, so the reported memory is the real use
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost

ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk '{print $2}') || true
export IMV_NODE_ALIAS=${ALIAS:-node-unknown}
echo "[serving_reliability_vla] job $JOB on $IMV_NODE_ALIAS, $(nproc) CPUs, openpi commit $(git -C "$OPENPI_ROOT/repo" rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || { echo "no GPU" >&2; exit 2; }

"$PY" -m integrations.serving_reliability.experiment --profile vla --backend openpi --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" --out "$OUT" --log-dir "$LOG_DIR" --stages "$STAGES" --replicas "$REPLICAS" \
    --load-processes 2 --label vla_gpu
STATUS=$?
echo "[serving_reliability_vla] experiment exit code $STATUS; results $OUT"
exit $STATUS
