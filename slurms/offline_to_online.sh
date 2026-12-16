#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
# imv-gpu: default  # one node with 4 GPUs; PER_GPU training processes share each GPU through CUDA MPS
#SBATCH --job-name=offline_to_online
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Offline-to-online RL on OGBench (Berkeley CS 185/285, Spring 2026, default final project).
# Lesson: reinforcement_learning/offline_to_online/README.md. Submit from the repository root:
#
#   tools/submit.sh --test-only slurms/offline_to_online.sh                          # check the request only
#   tools/submit.sh --time=0-00:40:00 --export=ALL,STAGE=pilot slurms/offline_to_online.sh   # load test, 20 min
#   tools/submit.sh --time=1-00:00:00 --export=ALL,STAGE=wave1 slurms/offline_to_online.sh
#       Parts I-III with the selection seeds (176 runs); the Section 4.1 and 4.2 runs start inside the same job
#       once the FQL runs of an environment pass step 500k
#   tools/submit.sh --time=1-00:00:00 --export=ALL,STAGE=wave3,PER_GPU=40 slurms/offline_to_online.sh
#       Part III on fresh seeds and the ablation (160 runs); reads the results of wave1
#   STAGE=wave2 runs the Section 4.1 and 4.2 runs alone. A stage skips the runs that already have done.json.
#   STAGE=wave1+wave3 runs the stages one after the other in one job; a stage that fails stops the job.
#   Then slurms/offline_to_online_deploy.sh: tables, figures, MuJoCo deployment, latency.
#
# Install once, on a machine with internet (see the README): the uv environment and the OGBench data sets.
#
# Variables:
#   STAGE      smoke, pilot, wave1, wave2 or wave3 (experiments.py), or several joined by "+". Default: pilot.
#   PER_GPU    training processes on each GPU at the same time. Default: 44 (4 x 44 = 176 processes: all of wave1).
#   MIB_PER_RUN  GPU memory of one run (default 1500 MiB, measured peak about 1400). experiments.py cuts
#              PER_GPU to 0.9 x GPU memory / MIB_PER_RUN, e.g. 27 on a 48 GB GPU, 49 on an 80 GB GPU.
#   TENSORBOARD_ROOT  TensorBoard event files go to $TENSORBOARD_ROOT/offline_to_online/<run>. Default:
#              $IMV_DATA/tensorboard. View: tensorboard --logdir "$TENSORBOARD_ROOT/offline_to_online"
#   O2O        data folder. Default: $IMV_DATA/offline_to_online
#   RUNS       output folder of the runs. Default: $O2O/runs/main (STAGE=smoke or pilot: $O2O/runs/<stage>_<job id>)
#   MPS        1 (default): a private CUDA MPS daemon, so that the kernels of all processes on a GPU run at the
#              same time; 0: none (the processes then take turns on the GPU).
#   SMI_EVERY  seconds between two samples of the GPU and CPU logs. Default: 15.
#   O2O_GPU_MEM_MIB  optional upper limit of the PyTorch memory of each run in MiB (measured peak: 670 MiB, plus
#              about 700 MiB of CUDA context outside this limit). Use it when the GPUs also serve another job.
#   ONLY       optional GROUP:ENV keys (comma separated): run only these parts of the stage, e.g.
#              ONLY=s1_fql:cube-single,s1_sacbc:cube-single. With CLAIM_HOURS=H, other jobs of the stage skip
#              these keys for H hours or until this job ends (two nodes share one stage).
# Outputs: $RUNS/<run group>/<run>/ (train.csv, eval.csv, online.csv, agent.pt, flags.json, log.pkl),
#          $RUNS/logs/ (one log for each run), $RUNS/monitor_<job id>/{gpu.csv, cpu.csv, node.txt, summary.txt},
#          $RUNS/manifests/<job id>.txt (the runs of the job), $RUNS/code_<job id>/ (the code that the job ran).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}

LESSON=$REPO/reinforcement_learning/offline_to_online
O2O=${O2O:-$IMV_DATA/offline_to_online}
STAGE=${STAGE:-pilot}
PER_GPU=${PER_GPU:-44}
JOB=${SLURM_JOB_ID:-local}
case $STAGE in
  smoke|pilot) RUNS=${RUNS:-$O2O/runs/${STAGE}_$JOB} ;;
  *) RUNS=${RUNS:-$O2O/runs/main} ;;
esac
MON=$RUNS/monitor_$JOB
mkdir -p "$RUNS" "$MON" || exit 1
PY=$O2O/venv/bin/python
[[ -x $PY ]] || { echo "missing $PY: build the environment first (README, Setup)"; exit 1; }
# The job runs a copy of the lesson code. A later edit in the repository cannot change a run in progress.
CODE=$RUNS/code_$JOB
mkdir -p "$CODE" && cp -r "$LESSON/experiments.py" "$LESSON/monitor_summary.py" "$LESSON/src" "$CODE"/ || exit 1
find "$CODE" -name __pycache__ -prune -exec rm -rf {} +
LESSON=$CODE

# Every process: one BLAS thread (more processes than cores), offline data and inductor cache local.
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=disabled MUJOCO_GL=egl
# All processes read the same three data sets (0.9 GB): copy them once into the memory of the node (/dev/shm).
LOCAL=${O2O_LOCAL:-/dev/shm}/o2o_$JOB
LOCAL_DATA=$LOCAL/ogbench_data
mkdir -p "$LOCAL_DATA" && cp "$O2O"/ogbench_data/*.npz "$LOCAL_DATA"/ || exit 1
export OGBENCH_DATA_DIR=$LOCAL_DATA
export TORCHINDUCTOR_CACHE_DIR=$LOCAL/inductor
export TORCHINDUCTOR_COMPILE_THREADS=1   # no pool of compile workers in each of the many processes

NGPU=$(nvidia-smi -L | wc -l)
GPUS=$(seq -s, 0 $((NGPU - 1)))
{
  echo "job $JOB stage $STAGE per_gpu $PER_GPU gpus $GPUS"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1
  echo "cores $(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)"
} | tee "$MON/node.txt"

# CUDA MPS: without it, the processes on one GPU take turns; with it, their kernels run at the same time.
if [[ ${MPS:-1} == 1 ]] && command -v nvidia-cuda-mps-control >/dev/null; then
  CUDA_MPS_PIPE_DIRECTORY=$(mktemp -d "$LOCAL/mps_XXXXXX") && export CUDA_MPS_PIPE_DIRECTORY
  export CUDA_MPS_LOG_DIRECTORY=$CUDA_MPS_PIPE_DIRECTORY/log
  mkdir -p "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then echo "[mps] daemon started"; else echo "[mps] no daemon"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
fi

# GPU log: utilization and memory of each GPU. CPU log: busy share of all cores from /proc/stat, and load.
EVERY=${SMI_EVERY:-15}
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
  --format=csv,nounits -l "$EVERY" > "$MON/gpu.csv" &
SMI=$!
(
  echo "time,cpu_busy_percent,load1,processes"
  read -r _ a b c d e f g h _ < /proc/stat; prev_idle=$((d + e)); prev_total=$((a + b + c + d + e + f + g + h))
  while sleep "$EVERY"; do
    read -r _ a b c d e f g h _ < /proc/stat; idle=$((d + e)); total=$((a + b + c + d + e + f + g + h))
    busy=$(( 100 * ( (total - prev_total) - (idle - prev_idle) ) / (total - prev_total) ))
    prev_idle=$idle; prev_total=$total
    echo "$(date +%FT%T),$busy,$(cut -d' ' -f1 /proc/loadavg),$(pgrep -fc '[t]rain_offline_online.py')"
  done
) > "$MON/cpu.csv" &
CPU=$!
cleanup() {
  kill "$SMI" "$CPU" 2>/dev/null
  [[ -n ${CUDA_MPS_PIPE_DIRECTORY:-} ]] && echo quit | nvidia-cuda-mps-control
  rm -rf "$LOCAL"
}
trap cleanup EXIT

EXTRA=()
[[ -n ${ONLY:-} ]] && EXTRA=(--only "$ONLY" --claim_hours "${CLAIM_HOURS:-0}")
code=0
for S in ${STAGE//+/ }; do
  echo "== $(date +%T) stage $S into $RUNS"
  "$PY" "$LESSON/experiments.py" run "$S" --out "$RUNS" --gpus "$GPUS" --per_gpu "$PER_GPU" --python "$PY" "${EXTRA[@]}"
  code=$?
  echo "== $(date +%T) stage $S exit $code"
  [[ $code == 0 ]] || break
done
"$PY" "$LESSON/monitor_summary.py" "$MON" --runs "$RUNS/$STAGE" | tee "$MON/summary.txt"
exit $code
