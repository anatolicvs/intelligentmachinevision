#!/usr/bin/env bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
# imv-gpu: default  # vLLM needs CUDA 13 (no V100); Nemotron Nano 9B v2 in bfloat16 needs about 18 GB. Uses all GPUs
#SBATCH --job-name=vla_live
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The live VLA test of integrations/rerun_web/live (ours), on one whole node. Submit from the repository root:
#
#   tools/submit.sh integrations/rerun_web/live/live_job.sh
#   HOLD=60 tools/submit.sh integrations/rerun_web/live/live_job.sh     # keep the page up 60 min after the tests
#
# GPU 0: the vLLM embedding server (serve_embed.sh) and SLOTS_ON_VLLM_GPU policy servers, which start after vLLM
# is ready. GPUs 1 to N-1: SLOTS_PER_GPU policy servers each (policy_server.py). Each policy server has one
# simulator worker on the CPU (sim_worker.py, EGL cameras). The slot list alternates over the GPUs.
# One backend (backend.py) owns the queue, the Rerun gRPC server and the page. With one GPU (80 GB or more),
# all share GPU 0.
#
# Stages (STAGES, default all, in this order): embed (parity of the vectors), bench (vLLM throughput), browser
# (headless check), parity (policy with stored and vLLM vectors), paraphrases, load. Results: $OUT.
# Needs: the environments of vla/nemotron_vla (lesson, Playground), integrations/rerun_web/install_env.sh (browser
# check), this folder's install_env.sh (vllm_venv, live_venv), and the Hub copy of the checkpoints (CKPT_ROOT).
#
# Settings: OUT, CKPT_ROOT, CKPT (default so101_state_centered), SLOTS_PER_GPU (6), SLOTS_ON_VLLM_GPU (6),
# STAGES, HOLD (minutes), PORT (9300), GRPC_PORT (9876), VLLM_PORT (8100), VLLM_GPU_UTIL, MAX_QUEUE (32),
# LOAD_SESSIONS, PARITY_SEEDS (10), PARAPHRASE_SEEDS (0: the 4 seeds of paraphrases.json), EPISODE_TIMEOUT (120 s),
# EMBED_BATCHING (0: one instruction at a time to vLLM; 1: backend.py --embed-batching).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
NVLA=${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}
export NEMOTRON_VLA_ROOT=$NVLA
DATA=$IMV_DATA/rerun_web
PY=$NVLA/venv/bin/python                       # lesson: transformers, RADIO, the policy
PGPY=$NVLA/playground_src/.venv/bin/python     # MuJoCo Playground: the simulator
RRPY=$DATA/venv/bin/python                     # Playwright and Chrome for Testing: the browser check
LPY=$DATA/live_venv/bin/python                 # FastAPI, rerun-sdk 0.37.1: the backend and the clients
export VLLM_VENV=$DATA/vllm_venv
CKPT_ROOT=${CKPT_ROOT:-$DATA/hf/nemotron-vla-so101-metaworld/b5c5c6ade1ddf2b870e3676f34035a20e9c4a4de}
CKPT=${CKPT:-so101_state_centered}
OUT=${OUT:-$DATA/live_runs/${SLURM_JOB_ID:-manual}}
SLOTS_PER_GPU=${SLOTS_PER_GPU:-6}            # 6 sessions fill an RTX A6000; more add latency, not throughput (README 13.10)
SLOTS_ON_VLLM_GPU=${SLOTS_ON_VLLM_GPU:-6}
PARITY_SEEDS=${PARITY_SEEDS:-10}
PARAPHRASE_SEEDS=${PARAPHRASE_SEEDS:-0}
STAGES=${STAGES:-"embed bench browser parity paraphrases load"}
HOLD=${HOLD:-0}
PORT=${PORT:-9300}
GRPC_PORT=${GRPC_PORT:-9876}
VLLM_PORT=${VLLM_PORT:-8100}
MAX_QUEUE=${MAX_QUEUE:-32}
EPISODE_TIMEOUT=${EPISODE_TIMEOUT:-120}
EMBED_BATCHING=${EMBED_BATCHING:-0}
LOAD_SESSIONS=${LOAD_SESSIONS:-"1 2 4 8 12 16 24 32 48 64"}
DEPLOY=$NVLA/runs/main/eval/$CKPT/deploy.json
mkdir -p "$OUT"/{logs,ports,browser} || exit 1

export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export XDG_CACHE_HOME=$DATA/cache VLLM_CACHE_ROOT=$DATA/cache/vllm TRITON_CACHE_DIR=$DATA/cache/triton
export FLASHINFER_WORKSPACE_BASE=$DATA/cache
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MKL_CBWR=COMPATIBLE ATEN_CPU_CAPABILITY=default
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
export PYTHONPATH=$REPO

step() { echo "[vla_live] $(date +%H:%M:%S) $*"; }
fail() { echo "[vla_live] FAILED: $*" >&2; cleanup; exit 1; }
has() { [[ " $STAGES " == *" $1 "* ]]; }
PIDS=()
cleanup() {
  for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done
  sleep 3
  for p in "${PIDS[@]}"; do kill -9 "$p" 2>/dev/null; done
}
trap cleanup EXIT
wait_http() {  # wait_http URL SECONDS PID
  local t0=$SECONDS
  until curl -sf -o /dev/null "$1"; do
    kill -0 "$3" 2>/dev/null || return 1
    (( SECONDS - t0 > $2 )) && return 1
    sleep 5
  done
}
for f in "$PY" "$PGPY" "$RRPY" "$LPY" "$VLLM_VENV/bin/vllm"; do [[ -x $f ]] || fail "missing environment: $f"; done
[[ -f $CKPT_ROOT/$CKPT/model.safetensors ]] || fail "missing checkpoint $CKPT_ROOT/$CKPT"

NGPU=$(nvidia-smi -L | wc -l)
NCPU=${SLURM_CPUS_ON_NODE:-$(nproc --all)}
step "job ${SLURM_JOB_ID:-manual} node $(hostname) GPUs $NGPU cores $NCPU out $OUT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "$OUT/gpus.txt"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > "$OUT/gpu_util.csv" &
PIDS+=($!)
START=$(date +%s)
declare -A NSLOT
if (( NGPU > 1 )); then
  for g in $(seq 1 $((NGPU - 1))); do NSLOT[$g]=$SLOTS_PER_GPU; done
  NSLOT[0]=$SLOTS_ON_VLLM_GPU
  # Nemotron Nano 9B v2 takes about 18 GB in bfloat16; 0.5 of a 48 GB card leaves room for policy servers.
  if (( SLOTS_ON_VLLM_GPU > 0 )); then VLLM_GPU_UTIL=${VLLM_GPU_UTIL:-0.5}; else VLLM_GPU_UTIL=${VLLM_GPU_UTIL:-0.6}; fi
else NSLOT[0]=$SLOTS_PER_GPU; VLLM_GPU_UTIL=${VLLM_GPU_UTIL:-0.35}; fi
HF_GPU=$(( NGPU > 1 ? 1 : 0 ))

# ---- 1. vLLM on GPU 0; at the same time the transformers reference on GPU 1 and the simulators on the CPU. ----
step "vLLM embedding server on GPU 0 (gpu-memory-utilization $VLLM_GPU_UTIL)"
CUDA_VISIBLE_DEVICES=0 bash integrations/rerun_web/live/serve_embed.sh "$VLLM_PORT" \
    --gpu-memory-utilization "$VLLM_GPU_UTIL" > "$OUT/logs/vllm.log" 2>&1 &
VLLM_PID=$!
PIDS+=($VLLM_PID)

"$LPY" -m integrations.rerun_web.live.parity_embed texts --checkpoints "$CKPT_ROOT" --out "$OUT/texts.json" \
    || fail "texts"
if has embed; then
  step "transformers reference vectors on GPU $HF_GPU"
  CUDA_VISIBLE_DEVICES=$HF_GPU "$PY" -m integrations.rerun_web.live.parity_embed hf --texts "$OUT/texts.json" \
      --out "$OUT/embed_hf.npz" > "$OUT/logs/embed_hf.log" 2>&1 &
  HF_PID=$!
fi

SLOTS=()   # alternate over the GPUs: the first free slots of the backend then lie on different GPUs
for k in $(seq 1 "$(printf '%s\n' "${NSLOT[@]}" | sort -n | tail -n 1)"); do
  for g in $(seq 0 $((NGPU - 1))); do (( k <= ${NSLOT[$g]:-0} )) && SLOTS+=("$g"); done
done
(( ${#SLOTS[@]} > 0 )) || fail "no slots"
step "${#SLOTS[@]} slots, GPU of each: ${SLOTS[*]}; simulator workers start"
for i in "${!SLOTS[@]}"; do
  g=${SLOTS[$i]}
  rm -f "$OUT/ports/sim_$i.port"
  CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=0 "$PGPY" -m integrations.rerun_web.live.sim_worker \
      --port-file "$OUT/ports/sim_$i.port" > "$OUT/logs/sim_$i.log" 2>&1 &
  PIDS+=($!)
done

if has embed; then
  wait "$HF_PID" || { tail -n 30 "$OUT/logs/embed_hf.log" >&2; fail "transformers reference"; }
  grep -h "^\[parity_embed\]" "$OUT/logs/embed_hf.log"
fi

# ---- 2. Policy servers (after the reference run, so it measured its time alone). ----
start_policy() {  # start_policy SLOT
  local i=$1 g=${SLOTS[$1]}
  rm -f "$OUT/ports/policy_$i.port"
  CUDA_VISIBLE_DEVICES=$g "$PY" -m integrations.rerun_web.live.policy_server --checkpoint "$CKPT_ROOT/$CKPT" \
      --port-file "$OUT/ports/policy_$i.port" > "$OUT/logs/policy_$i.log" 2>&1 &
  PIDS+=($!)
}
step "policy servers: $CKPT"
for i in "${!SLOTS[@]}"; do   # those on the vLLM GPU wait: vLLM measures the free memory at its start
  (( NGPU > 1 && ${SLOTS[$i]} == 0 )) || start_policy "$i"
done
"$LPY" - "$OUT" "${SLOTS[@]}" <<'PY'
import json, sys
out, gpus = sys.argv[1], sys.argv[2:]
slots = [{"policy_port_file": f"{out}/ports/policy_{i}.port", "sim_port_file": f"{out}/ports/sim_{i}.port",
          "gpu": g} for i, g in enumerate(gpus)]
open(f"{out}/slots.json", "w").write(json.dumps(slots, indent=1))
PY

step "wait for vLLM"
wait_http "http://127.0.0.1:$VLLM_PORT/health" 1800 "$VLLM_PID" || { tail -n 40 "$OUT/logs/vllm.log" >&2; fail "vLLM"; }
step "vLLM ready after $(( $(date +%s) - START )) s"
if (( NGPU > 1 )); then for i in "${!SLOTS[@]}"; do (( ${SLOTS[$i]} == 0 )) && start_policy "$i"; done; fi
grep -iE "chunked prefill|prefix caching|pooling|Resolved|hybrid|attn_type|KV cache|mamba" "$OUT/logs/vllm.log" \
    | head -n 30 > "$OUT/vllm_config_lines.txt"

if has embed; then
  step "embedding parity"
  "$LPY" -m integrations.rerun_web.live.parity_embed vllm --texts "$OUT/texts.json" --out "$OUT/embed_vllm.npz" \
      --url "http://127.0.0.1:$VLLM_PORT" || fail "vLLM vectors"
  "$LPY" -m integrations.rerun_web.live.parity_embed compare --hf "$OUT/embed_hf.npz" --vllm "$OUT/embed_vllm.npz" \
      --checkpoints "$CKPT_ROOT" --out "$OUT/parity_embed.json" || fail "embedding parity"
fi
if has bench; then
  step "vLLM throughput (the policy servers load at the same time)"
  "$LPY" -m integrations.rerun_web.live.bench_embed --url "http://127.0.0.1:$VLLM_PORT" --out "$OUT/bench_embed.json" \
      2>&1 | tee "$OUT/logs/bench_embed.log"
fi

# ---- 3. The backend: queue, Rerun gRPC server, page, metrics. ----
step "page and backend"
"$LPY" -m integrations.rerun_web.live.build_live_site --out "$OUT/site" --cache "$DATA/npm" || fail "page"
"$LPY" -m integrations.rerun_web.live.backend --slots "$OUT/slots.json" --vllm-url "http://127.0.0.1:$VLLM_PORT" \
    --port "$PORT" --grpc-port "$GRPC_PORT" --site "$OUT/site" --run-dir "$OUT/backend" --max-queue "$MAX_QUEUE" \
    --episode-timeout "$EPISODE_TIMEOUT" $( (( EMBED_BATCHING )) && echo --embed-batching) --wait 1800 > "$OUT/logs/backend.log" 2>&1 &
BACKEND_PID=$!
PIDS+=($BACKEND_PID)
wait_http "http://127.0.0.1:$PORT/healthz" 1800 "$BACKEND_PID" || { tail -n 40 "$OUT/logs/backend.log" >&2; fail "backend"; }
step "backend ready after $(( $(date +%s) - START )) s: $(curl -s "http://127.0.0.1:$PORT/api/status")"
nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv > "$OUT/gpu_apps.csv"
nvidia-smi --query-gpu=index,pci.bus_id,memory.used,memory.total --format=csv >> "$OUT/gpu_apps.csv"

if has browser; then
  step "browser check"
  # transport|instruction|goal|tag. The gRPC check runs first, while the proxy holds no finished recording.
  for t in "grpc|lift the cube and hold it on the left|left|grpc_train_left" \
           "http|lift the cube and hold it on the right|right|http_train_right" \
           "http|put the cube on the right|right|http_new_right"; do
    IFS='|' read -r transport instruction goal tag <<< "$t"
    "$RRPY" -m integrations.rerun_web.live.check_live_browser --url "http://127.0.0.1:$PORT/" \
        --transport "$transport" --instruction "$instruction" --goal "$goal" --tag "$tag" --out "$OUT/browser" \
        > "$OUT/logs/browser_$tag.log" 2>&1
    echo "[vla_live] browser $tag exit $?"
  done
  tail -n 25 "$OUT"/logs/browser_*.log
fi
if has parity; then
  step "policy parity: stored vector against vLLM vector"
  "$LPY" -m integrations.rerun_web.live.run_eval parity --base "http://127.0.0.1:$PORT" --seeds "$PARITY_SEEDS" \
      --deploy "$DEPLOY" --out "$OUT/parity_policy.json" > "$OUT/logs/parity_policy.log" 2>&1
  echo "[vla_live] parity exit $?"; tail -n 40 "$OUT/logs/parity_policy.log"
fi
if has paraphrases; then
  step "new wordings"
  "$LPY" -m integrations.rerun_web.live.run_eval paraphrases --base "http://127.0.0.1:$PORT" \
      --seeds-per-wording "$PARAPHRASE_SEEDS" --out "$OUT/paraphrases.json" > "$OUT/logs/paraphrases.log" 2>&1
  echo "[vla_live] paraphrases exit $?"; tail -n 40 "$OUT/logs/paraphrases.log"
fi
if has load; then
  step "load test"
  # shellcheck disable=SC2086  # the session counts are separate words
  "$LPY" -m integrations.rerun_web.live.run_eval load --base "http://127.0.0.1:$PORT" --sessions $LOAD_SESSIONS \
      --out "$OUT/load.json" 2>&1 | tee "$OUT/logs/load.log"
fi
curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT/backend_metrics.txt"
curl -s "http://127.0.0.1:$VLLM_PORT/metrics" > "$OUT/vllm_metrics.txt"
step "tests done after $(( $(date +%s) - START )) s"

if (( HOLD > 0 )); then
  step "HOLD: the page stays up $HOLD min. From your computer, forward both ports through the login host:"
  step "  ssh -N -L $PORT:127.0.0.1:$PORT -L $GRPC_PORT:127.0.0.1:$GRPC_PORT -J <login host> <this node>"
  step "  then open http://localhost:$PORT/"
  sleep $(( HOLD * 60 ))
fi

kill "${PIDS[0]}" 2>/dev/null                    # the GPU sampler
"$LPY" -m integrations.rerun_web.live.report --run "$OUT" --wall "$(( $(date +%s) - START ))" \
    2>&1 | tee "$OUT/logs/report.log"
step "done"
