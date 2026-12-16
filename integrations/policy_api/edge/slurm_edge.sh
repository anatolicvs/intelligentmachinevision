#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
# imv-gpu: default  # 4 GPUs: parallel INT8 ablation, TRT engine builds, GPU benchmarks, preprocess and ROS 2 TRT live check
#SBATCH --job-name=policy_api_edge
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Edge inference and ROS 2 GPU verification for integrations/policy_api/{edge,ros2}.
# Submit from the repository root:
#   tools/submit.sh integrations/policy_api/edge/slurm_edge.sh
#   tools/submit.sh --export=ALL,SKIP_PREPROCESS=1,SKIP_ROS2=1 integrations/policy_api/edge/slurm_edge.sh
#
# Outputs:
#   integrations/policy_api/edge/results/{export,build,latency,accuracy,e2e,pipeline,preprocess_threads1,preprocess_threads8}.json
#   integrations/policy_api/ros2/results/pipeline_gpu_trt.json
#   $POLICY_API_ROOT/edge/vision_*.{onnx,engine} and logs/gpu_<job>.csv

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
# shellcheck source=/dev/null
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1

ROOT=${POLICY_API_ROOT:-$IMV_DATA/policy_api}
EDGE=${POLICY_API_EDGE_DIR:-$ROOT/edge}
PY=$ROOT/edge_venv/bin/python
JOB=${SLURM_JOB_ID:-manual}
FORCE=${FORCE:-0}
SKIP_PREPROCESS=${SKIP_PREPROCESS:-0}
SKIP_ROS2=${SKIP_ROS2:-0}
ITERS=${ITERS:-300}
CALLS=${CALLS:-256}

[[ -x $PY ]] || { echo "[edge_job] missing $PY: run integrations/policy_api/edge/install_env.sh" >&2; exit 2; }
mkdir -p "$EDGE/logs"

ALIAS=$(pixi run --frozen -e pora python "$REPO/tools/public_export.py" pseudonym "$(hostname -s)" \
        2>/dev/null | awk 'END {print $NF}') || true
export IMV_NODE_ALIAS=${ALIAS:-node-unknown}
export POLICY_API_ROOT=$ROOT
export POLICY_API_EDGE_DIR=$EDGE
export EDGE_HOST_NOTE="dedicated 4-GPU job $JOB on $IMV_NODE_ALIAS"

step() { echo "[edge_job] $(date +%H:%M:%S) $*"; }
step "job $JOB on $IMV_NODE_ALIAS, $(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) CPUs"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || { echo "no GPU" >&2; exit 2; }

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv,noheader,nounits -lms 1000 > "$EDGE/logs/gpu_${JOB}.csv" &
SMI=$!
trap 'kill "$SMI" 2>/dev/null || true' EXIT

# Step 1: Controlled INT8 quantization ablation across GPUs (each copies vision_fp32.onnx to a private temp dir).
step "step 1: INT8 ablation exports (skipping already exported unless FORCE=1)"
PIDS=()
if (( FORCE )) || [[ ! -f "$EDGE/vision_int8_max_fp32hp.onnx" ]]; then
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 bash integrations/policy_api/edge/run.sh export \
      --skip fp32 fp16 --methods max --high-precision-dtype fp32 --tag fp32hp \
      --out-json "$EDGE/export_fp32hp.json" > "$EDGE/logs/export_fp32hp_${JOB}.log" 2>&1 &
  PIDS+=($!)
fi
if (( FORCE )) || [[ ! -f "$EDGE/vision_int8_max_fp16_nomha.onnx" ]]; then
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 bash integrations/policy_api/edge/run.sh export \
      --skip fp32 fp16 --methods max --high-precision-dtype fp16 --disable-mha-qdq --tag fp16_nomha \
      --out-json "$EDGE/export_fp16_nomha.json" > "$EDGE/logs/export_fp16_nomha_${JOB}.log" 2>&1 &
  PIDS+=($!)
fi
if (( FORCE )) || [[ ! -f "$EDGE/vision_int8_max_fp32hp_nomha.onnx" ]]; then
  CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=16 bash integrations/policy_api/edge/run.sh export \
      --skip fp32 fp16 --methods max --high-precision-dtype fp32 --disable-mha-qdq --tag fp32hp_nomha \
      --out-json "$EDGE/export_fp32hp_nomha.json" > "$EDGE/logs/export_fp32hp_nomha_${JOB}.log" 2>&1 &
  PIDS+=($!)
fi
for pid in "${PIDS[@]+"${PIDS[@]}"}"; do
  wait "$pid" || step "warning: export pid $pid exited $?"
done

# Merge new INT8 ablation reports into edge/results/export.json without clobbering existing precisions.
"$PY" -c '
import json, pathlib
edge = pathlib.Path("'"$EDGE"'")
res = pathlib.Path("integrations/policy_api/edge/results/export.json")
base = json.loads(res.read_text()) if res.exists() else {}
for tag in ("fp32hp", "fp16_nomha", "fp32hp_nomha"):
    p = edge / f"export_{tag}.json"
    if p.exists():
        d = json.loads(p.read_text())
        k = f"int8_max_{tag}"
        if k in d:
            base[k] = d[k]
res.write_text(json.dumps(base, indent=1) + "\n")
(edge / "export.json").write_text(json.dumps(base, indent=1) + "\n")
print("[edge_job] export.json keys:", sorted(base.keys()))
'

# Step 2: Build missing TensorRT 11.5 engines in parallel across 4 GPUs (workspace 32 GiB for FP32 batch-32).
step "step 2: TensorRT engine builds across 4 GPUs (workspace 32 GiB)"
ALL_PRECS=(fp32 fp16 int8_entropy int8_max int8_max_fp32hp int8_max_fp16_nomha int8_max_fp32hp_nomha)
NEED=()
for p in "${ALL_PRECS[@]}"; do
  if [[ -f "$EDGE/vision_${p}.onnx" ]] && { (( FORCE )) || [[ ! -f "$EDGE/vision_${p}.engine" ]]; }; then
    NEED+=("$p")
  fi
done
step "engines to build: ${NEED[*]:-none}"

BPIDS=()
for idx in "${!NEED[@]}"; do
  gpu=$(( idx % 4 ))
  p=${NEED[$idx]}
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=16 bash integrations/policy_api/edge/run.sh trt_engine build \
      --precisions "$p" --workspace-gib 32.0 --no-merge > "$EDGE/logs/build_${p}_${JOB}.log" 2>&1 &
  BPIDS+=($!)
done
for pid in "${BPIDS[@]+"${BPIDS[@]}"}"; do
  wait "$pid" || step "warning: build pid $pid exited $?"
done

# Inspect all built engines to refresh layer_output_dtypes and merge into edge/results/build.json.
CUDA_VISIBLE_DEVICES=0 bash integrations/policy_api/edge/run.sh trt_engine inspect || exit 3

# Collect all successfully built TRT variants in deterministic order.
VARIANTS=(torch_fp32 torch_fp16)
for p in "${ALL_PRECS[@]}"; do
  [[ -f "$EDGE/vision_${p}.engine" ]] && VARIANTS+=("trt_${p}")
done
step "variants to benchmark: ${VARIANTS[*]}"

# Step 3: Run latency (GPU 0), accuracy (GPU 1), e2e (GPU 2), pipeline (GPU 3) in parallel.
step "step 3: GPU benchmarks across 4 GPUs (iters=$ITERS calls=$CALLS)"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 bash integrations/policy_api/edge/run.sh bench latency \
    --iters "$ITERS" --warmup 50 --calls "$CALLS" --variants "${VARIANTS[@]}" \
    > "$EDGE/logs/bench_latency_${JOB}.log" 2>&1 &
L0=$!
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 bash integrations/policy_api/edge/run.sh bench accuracy \
    --frames 128 --variants "${VARIANTS[@]}" \
    > "$EDGE/logs/bench_accuracy_${JOB}.log" 2>&1 &
L1=$!
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=16 bash integrations/policy_api/edge/run.sh bench e2e \
    --frames 64 --variants "${VARIANTS[@]}" \
    > "$EDGE/logs/bench_e2e_${JOB}.log" 2>&1 &
L2=$!
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=16 bash integrations/policy_api/edge/run.sh bench pipeline \
    --repeats 30 \
    > "$EDGE/logs/bench_pipeline_${JOB}.log" 2>&1 &
L3=$!
wait $L0; SL0=$?
wait $L1; SL1=$?
wait $L2; SL2=$?
wait $L3; SL3=$?
step "step 3 bench exit codes: latency=$SL0 accuracy=$SL1 e2e=$SL2 pipeline=$SL3"

SP1=0; SP8=0; SR=0
if (( ! SKIP_PREPROCESS )); then
  step "step 4: preprocessing measurements (threads 1 and 8)"
  CUDA_VISIBLE_DEVICES=0 bash integrations/policy_api/edge/run.sh preprocess --frames 300 --threads 1 \
      > "$EDGE/logs/preprocess_t1_${JOB}.log" 2>&1
  SP1=$?
  CUDA_VISIBLE_DEVICES=0 bash integrations/policy_api/edge/run.sh preprocess --frames 300 --threads 8 \
      > "$EDGE/logs/preprocess_t8_${JOB}.log" 2>&1
  SP8=$?
  step "step 4 preprocess exit codes: t1=$SP1 t8=$SP8"
fi

if (( ! SKIP_ROS2 )); then
  step "step 5: live ROS 2 GPU Florence-2 + TRT FP16 pipeline verification"
  CUDA_VISIBLE_DEVICES=0 bash integrations/policy_api/ros2/run.sh experiments gpu_trt --duration 10.0 \
      > "$EDGE/logs/ros2_gpu_trt_${JOB}.log" 2>&1
  SR=$?
  step "step 5 ros2 gpu_trt exit code: $SR"
fi

if (( SL0 || SL1 || SL2 || SL3 || SP1 || SP8 || SR )); then
  step "one or more stages returned non-zero (SL0=$SL0 SL1=$SL1 SL2=$SL2 SL3=$SL3 SP1=$SP1 SP8=$SP8 SR=$SR)"
  exit 1
fi
step "all stages completed cleanly"
