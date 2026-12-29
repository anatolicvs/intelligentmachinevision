#!/bin/bash
#SBATCH --time=0-05:00:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=flow_rl_steering
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# RL post-training of a frozen flow policy: residual RL against noise steering (vla/flow_rl_steering/README.md).
# Submit from the repository root:
#
#   sbatch slurms/flow_rl_steering.sh
#   sbatch --export=ALL,STAGES="probe report" slurms/flow_rl_steering.sh    # some stages again
#
# Stages (STAGES, default "test pretrain oracle rl probe report"):
#   test      pytest of the lesson
#   pretrain  demonstrations and behavior cloning of two base policies, OUT/narrow and OUT/wide, one GPU each
#   oracle    feasibility of each action space toward a box-aware expert (oracle.py), both bases
#   rl        all RL runs (sweep.py): as many at a time as MEM_LIMIT GiB of each GPU holds; finished runs are skipped
#               each base: 4 methods x 2 variants x SEEDS, and DSRL-SAC with b = 3 on "blocked" x SEEDS
#   probe     support probe (probe.py), both bases
#   report    results/*.json, figures and README tables (report.py), copies of the resource logs
#
# Variables:
#   OUT          data folder. Default $IMV_DATA/flow_rl_steering/main
#   STAGES       stages to run, see above
#   SEEDS        RL seeds for each method and variant. Default 16
#   BUDGET       control steps of each RL run. Default 2000000
#   RUN_ARGS     more options of run.py for every RL run, for example "--sac-updates 32 --sac-batch 1024". Default empty
#   PROCS        most RL processes at the same time. Default: the cores of the job (one for each core)
#   MEM_LIMIT    GiB of each GPU that the sweep plans to fill with runs. Default: 90 % of the smallest GPU
#   NAV_THREADS  C threads of mujoco.rollout in each RL process. Default 1
#   MPS          1: start the CUDA MPS daemon, so that the processes of one GPU run their kernels at the same time.
#                Default 1
#   RESULTS      folder of the small results in git. Default vla/flow_rl_steering/results
#   TENSORBOARD_ROOT  folder of the TensorBoard events. Default $IMV_DATA/tensorboard
#                View: tensorboard --logdir "$TENSORBOARD_ROOT/flow_rl_steering"
# Outputs: OUT/{narrow,wide}/{base.pt,pretrain.json,oracle.json,probe.json,runs/}, OUT/jobs/<job id>/ with
# nvidia_smi.csv (every 5 s), cpu_mpstat.log (every 5 s), loadavg.log (every 5 s).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}

OUT=${OUT:-$IMV_DATA/flow_rl_steering/main}
STAGES=${STAGES:-test pretrain oracle rl probe report}
SEEDS=${SEEDS:-16}
BUDGET=${BUDGET:-2000000}
RUN_ARGS=${RUN_ARGS:-}
NAV_THREADS=${NAV_THREADS:-1}
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
MPS=${MPS:-1}
RESULTS=${RESULTS:-vla/flow_rl_steering/results}
JOB=${SLURM_JOB_ID:-local}
J=$OUT/jobs/$JOB
mkdir -p "$J" "$OUT/narrow" "$OUT/wide" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 NAV_THREADS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=(pixi run --frozen python)
NCPU=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
PROCS=${PROCS:-$NCPU}
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
if [[ -z ${MEM_LIMIT:-} ]]; then
  MEM_LIMIT=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null |
              sort -n | head -n 1 | awk '{printf "%.0f", 0.9 * $1 / 1024}')
fi
echo "[flow_rl] job $JOB, $NGPU GPUs, $NCPU cores, stages: $STAGES, seeds $SEEDS, budget $BUDGET, procs $PROCS," \
  "memory plan ${MEM_LIMIT:-0} GiB per GPU"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee "$J/gpu.txt"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 5 > "$J/nvidia_smi.csv" &
MON=($!)
if command -v mpstat >/dev/null; then mpstat 5 > "$J/cpu_mpstat.log" & MON+=($!); fi
(while true; do echo "$(date +%s) $(cat /proc/loadavg)"; sleep 5; done) > "$J/loadavg.log" & MON+=($!)
cleanup() {
  kill "${MON[@]}" 2>/dev/null
  if [[ -n ${CUDA_MPS_PIPE_DIRECTORY:-} ]]; then echo quit | nvidia-cuda-mps-control; fi
}
trap cleanup EXIT
T0=$(date +%s)
RC=0
gpu() { echo $(( $1 % (NGPU > 0 ? NGPU : 1) )); }

if [[ " $STAGES " == *" test "* ]]; then
  "${PY[@]}" -m pytest vla/flow_rl_steering/tests -q 2>&1 | tail -3 | tee "$J/tests.txt" || RC=1
fi

if [[ " $STAGES " == *" pretrain "* ]]; then
  echo "[flow_rl] pretrain $(date +%T)"
  i=0
  for style in narrow wide; do
    CUDA_VISIBLE_DEVICES=$(gpu $i) OMP_NUM_THREADS=8 "${PY[@]}" -m vla.flow_rl_steering.pretrain --style $style \
      --out "$OUT/$style" > "$J/pretrain_$style.log" 2>&1 &
    i=$((i + 1))
  done
  wait -n; RC=$((RC | $?)); wait -n; RC=$((RC | $?))
  grep "\[pretrain\]" "$J"/pretrain_*.log
fi

if [[ " $STAGES " == *" oracle "* ]]; then
  echo "[flow_rl] oracle $(date +%T)"
  i=0
  for style in narrow wide; do
    CUDA_VISIBLE_DEVICES=$(gpu $i) OMP_NUM_THREADS=8 "${PY[@]}" -m vla.flow_rl_steering.oracle \
      --base "$OUT/$style/base.pt" --out "$OUT/$style/oracle.json" > "$J/oracle_$style.log" 2>&1 &
    i=$((i + 1))
  done
  wait -n; RC=$((RC | $?)); wait -n; RC=$((RC | $?))
  grep "\[oracle\]" "$J"/oracle_*.log
fi

if [[ " $STAGES " == *" rl "* ]]; then
  echo "[flow_rl] rl $(date +%T)"
  if [[ $MPS == 1 ]] && command -v nvidia-cuda-mps-control >/dev/null; then
    # The pipe folder is on the local disk of the node: a socket on a network file system can fail.
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_${USER}_$JOB CUDA_MPS_LOG_DIRECTORY=$J/mps_log
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if nvidia-cuda-mps-control -d > "$J/mps_start.txt" 2>&1; then echo "[flow_rl] MPS daemon started"; else
      echo "[flow_rl] MPS daemon failed ($J/mps_start.txt), processes share the GPUs by time slices"
      unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    fi
  fi
  "${PY[@]}" -m vla.flow_rl_steering.sweep --seeds "$SEEDS" --procs "$PROCS" --gpus "$NGPU" --mem-limit "${MEM_LIMIT:-0}" \
    --group "$OUT/narrow|nominal,blocked|res_ppo,noise_ppo,dsrl_sac,res_sac||--budget $BUDGET $RUN_ARGS" \
    --group "$OUT/narrow|blocked|dsrl_sac|_b3|--budget $BUDGET --bound 3.0 $RUN_ARGS" \
    --group "$OUT/wide|nominal,blocked|res_ppo,noise_ppo,dsrl_sac,res_sac||--budget $BUDGET $RUN_ARGS" \
    --group "$OUT/wide|blocked|dsrl_sac|_b3|--budget $BUDGET --bound 3.0 $RUN_ARGS" 2>&1 | tee "$J/sweep.log" || RC=1
  if [[ -n ${CUDA_MPS_PIPE_DIRECTORY:-} ]]; then echo quit | nvidia-cuda-mps-control; unset CUDA_MPS_PIPE_DIRECTORY; fi
fi

if [[ " $STAGES " == *" probe "* ]]; then
  echo "[flow_rl] probe $(date +%T)"
  i=0
  for style in narrow wide; do
    CUDA_VISIBLE_DEVICES=$(gpu $i) OMP_NUM_THREADS=8 "${PY[@]}" -m vla.flow_rl_steering.probe --run-dir "$OUT/$style" \
      --out "$OUT/$style/probe.json" > "$J/probe_$style.log" 2>&1 &
    i=$((i + 1))
  done
  wait -n; RC=$((RC | $?)); wait -n; RC=$((RC | $?))
  grep "\[probe\]" "$J"/probe_*.log
fi

if [[ " $STAGES " == *" report "* ]]; then
  echo "[flow_rl] report $(date +%T)"
  "${PY[@]}" -m vla.flow_rl_steering.report --root "$OUT" --results "$RESULTS" --job-logs "$J" \
    --readme vla/flow_rl_steering/README.md || RC=1
fi

echo "[flow_rl] done in $(( $(date +%s) - T0 )) s, status $RC"
exit $RC
