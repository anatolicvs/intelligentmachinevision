#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
# imv-gpu: default  # small networks; any GPU class with CUDA 12 works. Uses all GPUs and cores of the node
#SBATCH --job-name=epiflow_drone
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Safe offline RL on the X2 gate course (integrations/drone_mujoco/safe_offline/README.md).
# Submit from the repository root:
#
#   tools/submit.sh slurms/epiflow_drone.sh                                   # scripted data set
#   tools/submit.sh --export=ALL,DATA=shared slurms/epiflow_drone.sh          # data set of rl/dataset.py
#
# Stages:
#   data     scripted pilot + noise + random actions (safe_offline/scripted.py), on all cores; skipped
#            when the file exists or DATA=shared
#   train    EpiFlow, flow BC, IQL (5 seeds each) and the tau/lambda sweep (3 seeds each), round robin over
#            all GPUs; each finished run goes to the held-out evaluation (rl/evaluate.py protocol) on CPU
#   report   summary JSON into $R
#
# Settings: STAGES (default "data train report"), DATA (scripted | shared | a path), STEPS (default 100000),
#           PER_GPU (default 6), VARIANTS (list with ':' between names, default all; sbatch --export
#           splits on commas), RUN (default the Slurm job id),
#           DATA_STEPS (transitions of the scripted data set, default 1000000),
#           MPS (1, default: a private CUDA MPS daemon for the job; 0: none).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
E=${EPIFLOW_ROOT:-$IMV_DATA/epiflow}
STAGES=${STAGES:-data train report}
RUN=${RUN:-${SLURM_JOB_ID:-local}}
R=$E/drone/runs/$RUN
PER_GPU=${PER_GPU:-6}
VARIANTS=${VARIANTS:-}; VARIANTS=${VARIANTS//:/,}
DATA=${DATA:-scripted}
case "$DATA" in
  scripted) DATA_FILE=$E/drone/scripted_${DATA_STEPS:-1000000}.hdf5 ;;
  shared) DATA_FILE=$IMV_DATA/drone_mujoco/offline/x2_gates_mixed.hdf5 ;;
  *) DATA_FILE=$DATA ;;
esac
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
NCPU_ALL=$(nproc --all)
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 $E/venv_ours/bin/python"
mkdir -p "$R" || exit 1
echo "[drone] node GPUs=$NGPU cpus(all)=$NCPU_ALL stages=$STAGES data=$DATA_FILE run=$R"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$R/gpu_util.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
# CUDA MPS: without it, the processes on one GPU take turns; with it, their kernels run at the same time
# (bench_gpu.py on an A100: 3.6x the updates per second at batch 256 with 12 processes, 2x at batch 1024).
if [ "${MPS:-1}" = 1 ] && command -v nvidia-cuda-mps-control >/dev/null; then
  CUDA_MPS_PIPE_DIRECTORY=$(mktemp -d "${TMPDIR:-/tmp}/imv_mps_XXXXXX") && export CUDA_MPS_PIPE_DIRECTORY
  export CUDA_MPS_LOG_DIRECTORY=$CUDA_MPS_PIPE_DIRECTORY/log
  mkdir -p "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then
    echo "[mps] daemon started"
    trap 'echo quit | nvidia-cuda-mps-control; kill $SMI 2>/dev/null' EXIT
  else
    echo "[mps] daemon did not start; the processes take turns"
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
  fi
fi
T0=$(date +%s)
WORKERS=$(( NCPU_ALL > 16 ? NCPU_ALL - 8 : 4 ))

if [[ " $STAGES " == *" data "* && "$DATA" == scripted && ! -s $DATA_FILE ]]; then
  echo "[data] start $(date) on $WORKERS processes"
  $PY -m integrations.drone_mujoco.safe_offline.scripted --out "$DATA_FILE" \
    --steps "${DATA_STEPS:-1000000}" --procs "$WORKERS" || { echo "[data] failed"; exit 1; }
  echo "[data] done after $(( $(date +%s) - T0 )) s"
fi

if [[ " $STAGES " == *" train "* ]]; then
  echo "[train] start $(date)"
  $PY -m integrations.drone_mujoco.safe_offline.run run --data "$DATA_FILE" --work "$R" \
    --gpus "$NGPU" --per-gpu "$PER_GPU" --cpu "$WORKERS" ${STEPS:+--steps "$STEPS"} ${VARIANTS:+--variants "$VARIANTS"} \
    || echo "[train] some runs failed"
  echo "[train] done $(date) after $(( $(date +%s) - T0 )) s"
fi

if [[ " $STAGES " == *" report "* ]]; then
  $PY -m integrations.drone_mujoco.safe_offline.run summary --work "$R" --out "$R/summary.json"
fi

kill $SMI 2>/dev/null
python3 - "$R/gpu_util.csv" <<'EOF'
import csv, sys, collections
util = collections.defaultdict(list)
with open(sys.argv[1]) as f:
    for row in csv.reader(f):
        if len(row) < 4 or not row[1].strip().isdigit():
            continue
        util[int(row[1])].append(float(row[2].split()[0]))
for gpu, vals in sorted(util.items()):
    print(f"[gpu_util] GPU {gpu}: mean {sum(vals) / len(vals):.1f} % over {len(vals)} samples")
EOF
echo "[drone] wall time $(( $(date +%s) - T0 )) s"
