#!/bin/bash
#SBATCH --time=0-00:30:00
#SBATCH --nodes=1
# imv-gpu: default
#SBATCH --job-name=mlsysbook_quant
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#
# Quantization run of the mlsysbook lesson alone: one training seed on each GPU of the node, early stopping on the
# validation loss, then 7 quantization variants for each seed. Submit from the repository root:
#
#   tools/submit.sh integrations/mlsysbook/slurm_quant.sh
#
# Writes results/quantization_seed<i>.json for each GPU, results/quantization.json (seed 0) and the weights in
# $MLSYSBOOK_ROOT/checkpoints/<job>/char_gpt_seed<i>/. TensorBoard: $TENSORBOARD_ROOT/mlsysbook/.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual}
export MLSYSBOOK_ROOT=${MLSYSBOOK_ROOT:-$IMV_DATA/mlsysbook}
PY=$MLSYSBOOK_ROOT/venv/bin/python
OUT=${OUT:-$REPO/integrations/mlsysbook/results}
STEPS=${STEPS:-2000}
RUN=$MLSYSBOOK_ROOT/runs/$JOB
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export PYTHONNOUSERSITE=1
export CS249R_COMMIT=$(git -C third_party/cs249r_book rev-parse HEAD)
mkdir -p "$RUN/code/integrations" "$OUT"
cp -r integrations/mlsysbook "$RUN/code/integrations/"
rm -rf "$RUN/code/integrations/mlsysbook/results"
export PYTHONPATH=$RUN/code
ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk 'END {print $NF}') || true
export IMV_NODE_ALIAS=${ALIAS:-node-unknown}
NGPU=$(nvidia-smi -L | wc -l)
echo "[quant] job $JOB on $IMV_NODE_ALIAS, $NGPU GPUs, $STEPS steps per seed"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv -l 5 > "$RUN/nvidia_smi.csv" &
SMI=$!
PIDS=()
for ((i = 0; i < NGPU; i++)); do
  CUDA_VISIBLE_DEVICES=$i "$PY" -m integrations.mlsysbook.measure_gpu quant --seed "$i" --steps "$STEPS" \
      --text "$MLSYSBOOK_ROOT/data/tinyshakespeare.txt" --out "$OUT/quantization_seed$i.json" > "$RUN/quant_seed$i.log" 2>&1 &
  PIDS+=($!)
done
wait "${PIDS[@]}"
for ((i = 0; i < NGPU; i++)); do grep -E "keep step|Traceback" "$RUN/quant_seed$i.log" | sed "s/^/seed $i: /"; done
cp "$OUT/quantization_seed0.json" "$OUT/quantization.json"
kill "$SMI" 2>/dev/null
echo "[quant] done; logs in $RUN"
