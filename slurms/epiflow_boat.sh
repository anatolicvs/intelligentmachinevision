#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
# imv-gpu: default  # small networks; any GPU class with CUDA 12 works. Uses all GPUs and cores of the node
#SBATCH --job-name=epiflow_boat
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# EpiFlow on Safe Boat Navigation (reinforcement_learning/epiflow/README.md). Submit from the repository root:
#
#   tools/submit.sh slurms/epiflow_boat.sh
#   tools/submit.sh --export=ALL,STAGES=ours slurms/epiflow_boat.sh
#
# Install one time (see the README, section 4): the upstream venv and a git archive copy of upstream EpiFlow
# under $EPIFLOW_ROOT, and the venv of our PyTorch code.
#
# Stages:
#   upstream   upstream EpiFlow (JAX): 5 seeds of the main setting, the lambda sweep and the tau sweep of the
#              paper; then upstream evaluate_policy.py on CPU cores (500 fixed initial states; action noise)
#   ours       our PyTorch EpiFlow (reinforcement_learning/epiflow/epiflow.py), 5 seeds, same data, same
#              evaluation protocol, written from the paper
#   report     JSON summaries into $R (copied into reinforcement_learning/epiflow/results by hand after a check)
#
# All GPUs: training processes go round robin over the GPUs, several on each GPU (the networks are small).
# All cores: evaluation episodes run in parallel processes. $R/gpu_util.csv samples every GPU each 30 s.
#
# Settings:
#   STAGES         default "upstream ours report"
#   EPIFLOW_ROOT   default $IMV_DATA/epiflow
#   RUN            run folder under $EPIFLOW_ROOT/runs, default the Slurm job id
#   PER_GPU        training processes on one GPU at the same time, default 10
#   MAX_STEPS      shorter training for a smoke test (upstream EPIFLOW_MAX_STEPS)
#   VARIANTS       run_boat.py variants for the stage "ours", ':' between names (sbatch --export splits
#                  on commas), default all
#   MPS            1 (default): a private CUDA MPS daemon for the job; 0: none

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
E=${EPIFLOW_ROOT:-$IMV_DATA/epiflow}
STAGES=${STAGES:-upstream ours report}
RUN=${RUN:-${SLURM_JOB_ID:-local}}
R=$E/runs/$RUN
PER_GPU=${PER_GPU:-10}
VARIANTS=${VARIANTS:-}; VARIANTS=${VARIANTS//:/,}
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
NCPU=${SLURM_CPUS_ON_NODE:-$(nproc)}
NCPU_ALL=$(nproc --all)
mkdir -p "$R" || exit 1
echo "[epiflow] node GPUs=$NGPU cpus(slurm)=$NCPU cpus(all)=$NCPU_ALL stages=$STAGES run=$R"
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

# Evaluation workers: all cores of the node minus a few for the training processes.
EVAL_WORKERS=$(( NCPU_ALL > 16 ? NCPU_ALL - 8 : 4 ))

if [[ " $STAGES " == *" upstream "* ]]; then
  echo "[upstream] start $(date)"
  env -u PYTHONPATH PYTHONNOUSERSITE=1 "$E/venv_upstream/bin/python" -m reinforcement_learning.epiflow.upstream_boat run \
    --work "$R/upstream" --src "$E/src" --python "$E/venv_upstream/bin/python" \
    --gpus "$NGPU" --per-gpu "$PER_GPU" --cpu "$EVAL_WORKERS" ${MAX_STEPS:+--max-steps "$MAX_STEPS"} \
    || echo "[upstream] some runs failed"
  echo "[upstream] done $(date) after $(( $(date +%s) - T0 )) s"
fi

if [[ " $STAGES " == *" ours "* ]]; then
  echo "[ours] start $(date)"
  env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 "$E/venv_ours/bin/python" -m reinforcement_learning.epiflow.run_boat run \
    --work "$R/ours" --data "$E/src/data/boat-1M_mix.hdf5" --gpus "$NGPU" --per-gpu "$PER_GPU" --cpu "$EVAL_WORKERS" \
    ${MAX_STEPS:+--steps "$MAX_STEPS"} ${VARIANTS:+--variants "$VARIANTS"} || echo "[ours] some runs failed"
  echo "[ours] done $(date) after $(( $(date +%s) - T0 )) s"
fi

if [[ " $STAGES " == *" report "* ]]; then
  [[ -d $R/upstream ]] && env -u PYTHONPATH PYTHONNOUSERSITE=1 "$E/venv_upstream/bin/python" -m reinforcement_learning.epiflow.upstream_boat summary \
    --work "$R/upstream" --out "$R/upstream_summary.json"
  [[ -d $R/ours ]] && env -u PYTHONPATH PYTHONNOUSERSITE=1 "$E/venv_ours/bin/python" -m reinforcement_learning.epiflow.run_boat summary \
    --work "$R/ours" --out "$R/ours_summary.json"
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
echo "[epiflow] wall time $(( $(date +%s) - T0 )) s"
