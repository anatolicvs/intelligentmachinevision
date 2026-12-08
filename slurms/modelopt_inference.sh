#!/bin/bash
#SBATCH --time=0-00:20:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 7.5 or higher: the PyTorch and TensorRT builds of the environment need it
#SBATCH --job-name=modelopt_inference
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#
# ModelOpt inference, GPU run: build TensorRT engines from the ONNX files of two trained policies and measure
# latency, throughput, size and error of each way to run them.
# Guide: integrations/modelopt_inference/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/modelopt_inference.sh
#   tools/submit.sh --export=ALL,CALLS=500 slurms/modelopt_inference.sh          # smoke test
#
# Variables:
#   MODELOPT_PY  Python of the ModelOpt environment. Default $IMV_DATA/modelopt/venv/bin/python
#   DATA         folder with <model>_obs.npz. Default $IMV_DATA/modelopt/data
#   ARTIFACTS    folder for the model files. Default $IMV_DATA/modelopt/artifacts
#   OUT          results file of the GPU. Default integrations/modelopt_inference/results/latency_gpu.json
#                The CPU rows go to the same name with _cpu in place of _gpu.
#   MODELS       default "rp1_flat so101_vision"
#   CALLS        timed calls at batch 1. Default 5000
#   REBUILD      1: run build.py again in the job. Default 0: use the files of ARTIFACTS when they exist
#
# Steps: 1 unit tests (CPU), 2 build the files when they are missing (CPU), 3 the measurement on the GPU,
# 4 the measurement on one CPU thread of the same node, 5 one call of the command line with the INT8 engine.
# Install the environment and record the observations first: see the README, sections Prerequisites and Quickstart.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual}
PY=${MODELOPT_PY:-$IMV_DATA/modelopt/venv/bin/python}
DATA=${DATA:-$IMV_DATA/modelopt/data}
ARTIFACTS=${ARTIFACTS:-$IMV_DATA/modelopt/artifacts}
OUT=${OUT:-$REPO/integrations/modelopt_inference/results/latency_gpu.json}
MODELS=${MODELS:-rp1_flat so101_vision}
CALLS=${CALLS:-5000}
REBUILD=${REBUILD:-0}
export PYTHONNOUSERSITE=1

[[ -x $PY ]] || { echo "[modelopt_inference] $PY is missing. See the README, section Prerequisites." >&2; exit 2; }
# The results file holds a pseudonym of the node, never its name.
ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk '{print $2}') || true
export IMV_NODE_ALIAS=${ALIAS:-node-unknown}
echo "[modelopt_inference] job $JOB on $IMV_NODE_ALIAS, $(nproc) CPUs"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || { echo "no GPU" >&2; exit 2; }

echo "[modelopt_inference] step 1: unit tests"
"$PY" -m pytest integrations/modelopt_inference/tests -q -p no:cacheprovider -W ignore 2>&1 | tail -n 2

echo "[modelopt_inference] step 2: model files"
NEED=$REBUILD
for model in $MODELS; do [[ -f $ARTIFACTS/$model/manifest.json ]] || NEED=1; done
if [[ $NEED == 1 ]]; then
    # shellcheck disable=SC2086
    "$PY" -m integrations.modelopt_inference.build --models $MODELS --data "$DATA" --out "$ARTIFACTS" \
        --results "${OUT%/*}/build_job_$JOB.json" 2>&1 | grep -E "^\[build\]" || exit 3
else
    echo "[modelopt_inference] use the files of $(basename "$ARTIFACTS")/ (REBUILD=1 builds them again)"
fi

echo "[modelopt_inference] step 3: measurement on the GPU"
# shellcheck disable=SC2086
"$PY" -m integrations.modelopt_inference.measure --device cuda --models $MODELS --data "$DATA" \
    --artifacts "$ARTIFACTS" --calls "$CALLS" --results "$OUT" 2>&1 | grep --line-buffered -E "^\[measure\]|Error|error"
STATUS=${PIPESTATUS[0]}

echo "[modelopt_inference] step 4: measurement on one CPU thread"
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES="" "$PY" -m integrations.modelopt_inference.measure --device cpu --models $MODELS --data "$DATA" \
    --artifacts "$ARTIFACTS" --calls "$CALLS" --results "${OUT/_gpu/_cpu}" 2>&1 \
    | grep --line-buffered -E "^\[measure\]|Error|error"

echo "[modelopt_inference] step 5: command line, INT8 engine of the first model"
FIRST=${MODELS%% *}
"$PY" -m integrations.modelopt_inference.runtime "$ARTIFACTS/$FIRST/policy_int8.engine" --device cuda \
    --obs "$DATA/${FIRST}_obs.npz" --rows 2 2>&1 | tail -n 1

echo "[modelopt_inference] GPU measurement exit code $STATUS; results $(basename "$OUT")"
exit "$STATUS"
