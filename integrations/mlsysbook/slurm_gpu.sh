#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
# imv-gpu: default
#SBATCH --job-name=mlsysbook_gpu
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#
# GPU measurements of the mlsysbook lesson on one node with several GPUs (written for 4).
# Guide: integrations/mlsysbook/README.md. Submit from the repository root:
#
#   tools/submit.sh integrations/mlsysbook/slurm_gpu.sh
#
# Phase A, one measurement on each GPU at the same time:
#   GPU 0 roofline (copy, triad, GEMM sweep)   GPU 1 training memory (MLP, optimizers, checkpointing)
#   GPU 2 quantization (train a character transformer, then quantize it)   GPU 3 serving (T(b), real-time queue)
#   With fewer GPUs the four measurements run one after the other on GPU 0.
# Phase B, all GPUs together: AllReduce sweep (default NCCL and NCCL_ALGO=Ring) and data-parallel weak scaling.
# Phase C, CPU: summary.json from the results files and the MLSys·im datasheet values.
#
# Variables:
#   MLSYSBOOK_ROOT    default $IMV_DATA/mlsysbook (environment from integrations/mlsysbook/install_env.sh)
#   OUT               results folder. Default integrations/mlsysbook/results
#   TENSORBOARD_ROOT  default $IMV_DATA/tensorboard; runs go to $TENSORBOARD_ROOT/mlsysbook/
#   QUANT_STEPS       training steps of the character transformer. Default 5000
#
# The job copies the Python files first and runs the copy: an edit of the working tree cannot change it.
# It logs nvidia-smi and vmstat every 5 s into $MLSYSBOOK_ROOT/runs/<job>/.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual}
ROOT=${MLSYSBOOK_ROOT:-$IMV_DATA/mlsysbook}
PY=$ROOT/venv/bin/python
OUT=${OUT:-$REPO/integrations/mlsysbook/results}
QUANT_STEPS=${QUANT_STEPS:-5000}
RUN=$ROOT/runs/$JOB
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export PYTHONNOUSERSITE=1
export CS249R_COMMIT=$(git -C third_party/cs249r_book rev-parse HEAD)
[[ -x $PY ]] || { echo "[mlsysbook] $PY is missing. Run integrations/mlsysbook/install_env.sh first." >&2; exit 2; }
mkdir -p "$RUN/code/integrations" "$OUT"
cp -r integrations/mlsysbook "$RUN/code/integrations/"
rm -rf "$RUN/code/integrations/mlsysbook/results"
export PYTHONPATH=$RUN/code

# The results files hold a pseudonym of the node, never its name.
ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk 'END {print $NF}') || true
export IMV_NODE_ALIAS=${ALIAS:-node-unknown}
NGPU=$(nvidia-smi -L | wc -l)
echo "[mlsysbook] job $JOB on $IMV_NODE_ALIAS, $NGPU GPUs, $(env -u OMP_NUM_THREADS nproc) CPUs, commit $CS249R_COMMIT"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv -l 5 > "$RUN/nvidia_smi.csv" &
SMI=$!
vmstat -t 5 > "$RUN/vmstat.log" &
VMS=$!

echo "[mlsysbook] unit tests"
"$PY" -m pytest integrations/mlsysbook/tests -q -p no:cacheprovider 2>&1 | tail -n 2

M="$PY -m integrations.mlsysbook.measure_gpu"
# The memory sweep scales with the GPU: width 8192 (1.07 B parameters at 16 layers) needs about 45 GB.
MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | head -n 1)
WIDTH=$(( MEM_MIB > 70000 ? 8192 : 4096 ))
TEXT=$ROOT/data/tinyshakespeare.txt
echo "[mlsysbook] phase A"
if (( NGPU >= 4 )); then
  PIDS=()
  CUDA_VISIBLE_DEVICES=0 $M roofline --out "$OUT/roofline.json" > "$RUN/roofline.log" 2>&1 & PIDS+=($!)
  CUDA_VISIBLE_DEVICES=1 $M memory --out "$OUT/train_memory.json" --width "$WIDTH" > "$RUN/memory.log" 2>&1 & PIDS+=($!)
  CUDA_VISIBLE_DEVICES=2 $M quant --out "$OUT/quantization.json" --text "$TEXT" --steps "$QUANT_STEPS" > "$RUN/quant.log" 2>&1 & PIDS+=($!)
  CUDA_VISIBLE_DEVICES=3 $M serving --out "$OUT/serving.json" > "$RUN/serving.log" 2>&1 & PIDS+=($!)
  wait "${PIDS[@]}"
else
  CUDA_VISIBLE_DEVICES=0 $M roofline --out "$OUT/roofline.json" > "$RUN/roofline.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 $M memory --out "$OUT/train_memory.json" --width "$WIDTH" > "$RUN/memory.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 $M quant --out "$OUT/quantization.json" --text "$TEXT" --steps "$QUANT_STEPS" > "$RUN/quant.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 $M serving --out "$OUT/serving.json" > "$RUN/serving.log" 2>&1
fi
for f in roofline memory quant serving; do
  echo "[mlsysbook] $f: $(grep -c Traceback "$RUN/$f.log") tracebacks, last line: $(tail -n 1 "$RUN/$f.log")"
done

echo "[mlsysbook] phase B"
"$PY" -m integrations.mlsysbook.measure_allreduce --out "$OUT/allreduce.json" 2>&1 | tee "$RUN/allreduce.log" | grep -E "^\[|Error"

echo "[mlsysbook] phase C"
"$PY" -m integrations.mlsysbook.summarize --results "$OUT" 2>&1 | tail -n 30

kill "$SMI" "$VMS" 2>/dev/null
echo "[mlsysbook] done; logs in $RUN"
