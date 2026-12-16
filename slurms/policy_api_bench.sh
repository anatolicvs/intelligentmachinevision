#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
# imv-gpu: default  # 4 GPUs: one Ray Serve replica (one vLLM engine) on each
#SBATCH --job-name=policy_api_bench
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Policy API project, serving experiments: latency, scaling over 1, 2 and 4 replicas, a replica crash, emulated
# network delay with a local fallback, and overload with two queue policies. Guide: integrations/policy_api/README.md.
# Submit from the repository root:
#
#   tools/submit.sh --test-only slurms/policy_api_bench.sh
#   tools/submit.sh --export=ALL,SMOKE=1 slurms/policy_api_bench.sh       # smoke run, about 25 min
#   tools/submit.sh --export=ALL,ADAPTER=RUN/lora/seed0 slurms/policy_api_bench.sh
#
# Variables:
#   ADAPTER    LoRA adapter folder of the student (slurms/policy_api_pipeline.sh). Empty: the base student.
#   STAGES     default "latency,scale,kill,netem,overload" (bench.py).
#   RATE       clips per second for each stream. Default 2.
#   DEADLINE   real-time deadline from capture to answer, s. Default 0.5.
#   GPU_MEM    gpu_memory_utilization of each engine. Default 0.95.
#   SMOKE      1: short levels and runs, results in OUT only. Default 0.
#   OUT        run folder. Default $POLICY_API_ROOT/runs/bench_$SLURM_JOB_ID.
#   RESULTS    results file. Default integrations/policy_api/results/serving.json (SMOKE: in OUT).
#   TENSORBOARD_ROOT  event files go to $TENSORBOARD_ROOT/policy_api/<run>_<job>. Default $IMV_DATA/tensorboard.
#   GPUS       GPU indices for Ray, comma-separated. Default: CUDA_VISIBLE_DEVICES, else 0,1,2,3.
#   REPLICAS   replica counts of the scale stage. Default "1 2 4" (with fewer GPUs: 1, 2, ... up to the GPU count).
#   HOST_NOTE  text stored in the results file: where the run ran and what else ran on the node. Default empty.
#   KEEP       1: keep the stages of an existing RESULTS file that this run does not repeat. Default 0.
#   The script also runs as a step of another job (srun --jobid=J --overlap ... bash slurms/policy_api_bench.sh);
#   then set POLICY_API_JOB to a name of its own for the run folder and the Ray temp folder.
#   Runtime and folders: integrations/policy_api/job_env.sh (POLICY_API_ROOT, RUNTIME, VLLM_IMAGE, OMP_THREADS).
#
# GPU use is logged every 0.5 s to OUT/gpu.csv; Ray and vLLM metrics every 2 s to OUT/ray_metrics.jsonl.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
cd "$REPO" || exit 1
source integrations/policy_api/job_env.sh
ADAPTER=${ADAPTER:-}
STAGES=${STAGES:-latency,scale,kill,netem,overload}
RATE=${RATE:-2}
DEADLINE=${DEADLINE:-0.5}
GPU_MEM=${GPU_MEM:-0.95}
SMOKE=${SMOKE:-0}
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}
NGPU=$(awk -F, '{print NF}' <<< "$GPUS")
if [[ -z ${REPLICAS:-} ]]; then
  REPLICAS=""; for r in 1 2 4 8; do (( r <= NGPU )) && REPLICAS+="$r "; done
  (( NGPU != 1 && NGPU != 2 && NGPU != 4 && NGPU != 8 )) && REPLICAS+="$NGPU"
fi
export CUDA_VISIBLE_DEVICES=$GPUS
HOST_NOTE=${HOST_NOTE:-}
KEEP=${KEEP:-0}
OUT=${OUT:-$ROOT/runs/bench_$JOB}
RESULTS=${RESULTS:-$REPO/integrations/policy_api/results/serving.json}
(( SMOKE )) && RESULTS=$OUT/serving.json
mkdir -p "$OUT" || exit 1
check_runtime || exit 1
[[ -z $ADAPTER || -f $ADAPTER/adapter_config.json ]] || { echo "missing adapter $ADAPTER" >&2; exit 1; }
step() { echo "[policy_api_bench] $(date +%H:%M:%S) $*"; }
EXTRA=()
[[ -n $ADAPTER ]] && EXTRA+=(--adapter "$ADAPTER")
[[ -n ${STREAM_LEVELS:-} ]] && EXTRA+=(--stream-levels $STREAM_LEVELS)
if (( SMOKE )); then
  EXTRA+=(--stream-levels 2 8 --level-s 15 --kill-at-s 15 --kill-run-s 60 --netem-s 15 --rtt-ms 0 150
          --overload-s 20 --netem-streams 4 --fallback-streams 4)
fi

step "job $JOB node $(hostname) runtime $RUNTIME out $OUT stages $STAGES adapter ${ADAPTER:-none}"
nvidia-smi -i "$GPUS" --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpus.txt"
nvidia-smi -i "$GPUS" --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv,noheader,nounits -lms 500 > "$OUT/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

CPUS=${SLURM_CPUS_PER_TASK:-64}
RAY_CPUS=$(( CPUS > 24 ? CPUS - 16 : 8 ))     # 16 cores stay free for the client processes
# Ray, the benchmark and the Ray shutdown run in one shell, so all Ray processes live in the same runtime.
shrun "
set -u
python3 -m ray.scripts.scripts start --head --num-gpus=$NGPU --num-cpus=$RAY_CPUS --dashboard-host=127.0.0.1 --metrics-export-port=8090 --disable-usage-stats \
    > $OUT/ray_start.log 2>&1 || { cat $OUT/ray_start.log; exit 1; }
python3 -m integrations.policy_api.bench --run $OUT --out $RESULTS --gpu-csv $OUT/gpu.csv --stages $STAGES \
    --replicas $REPLICAS --host-note \"$HOST_NOTE\" $( (( KEEP )) && echo --keep) \
    --rate $RATE --deadline-s $DEADLINE --gpu-mem $GPU_MEM ${EXTRA[*]}
rc=\$?
python3 -m ray.scripts.scripts stop --force > /dev/null 2>&1
exit \$rc
"
rc=$?
kill $SMI 2>/dev/null
step "done rc=$rc: $RESULTS"
exit $rc
