#!/bin/bash
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
# imv-gpu: 80gb  # 80 GB of GPU memory (A100 80GB, H100, H200)
#SBATCH --job-name=cosmos3_libero_eval
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Cosmos 3 (third_party/_digests/cosmos-framework.md), steps d and e: a Cosmos3-Nano action policy on one LIBERO
# task suite, on a GPU node. The steps are the steps of third_party/cosmos-framework/docs/action_policy_libero_posttrain.md:88-131.
#   1. start the policy server of the framework (HTTP, Python 3.13): cosmos_framework.scripts.action_policy_server_libero,
#      through integrations/cosmos3/libero_policy_server.py, which switches the gated guardrail models off,
#   2. wait until the server answers on /,
#   3. integrations/cosmos3/policy_probe.py: real requests, the time for one action chunk, the fields on the wire,
#   4. run the LIBERO client of the framework (MuJoCo with EGL, Python 3.10), one call for each task:
#      cosmos_framework/simulation/libero/closed_loop_eval.py,
#   5. integrations/cosmos3/libero_report.py: one JSON line for each trial, in the form of vla/libero_eval,
#   6. stop the server, write the run summary.
# One job is one task suite. Submit from the repository root:
#
#   tools/submit.sh slurms/cosmos3_libero_eval.sh                                 # libero_10, 10 tasks x 50 trials, one job
#   tools/submit.sh --array=0-4 --time=04:00:00 slurms/cosmos3_libero_eval.sh     # the same in 5 jobs of 2 tasks each
#   tools/submit.sh --time=01:00:00 --export=ALL,TASK_IDS="0 1",TRIALS=2,OUT_DIR=$IMV_DATA/cosmos/libero_eval/smoke \
#       slurms/cosmos3_libero_eval.sh                                             # smoke run: 2 tasks x 2 trials
#
# The smoke run reads IMV_DATA: run "source tools/env.sh" in your shell first.
# Then: pixi run --frozen python integrations/cosmos3/libero_report.py compare \
#           --ours integrations/cosmos3/results/episodes_libero_10_<job>.jsonl \
#           --other vla/libero_eval/episodes/episodes_libero_10_26016086.jsonl
#
# GPU: the checkpoint has 31.5 GB of weights. The GPU class 80gb selects GPUs with 80 GB or more. It is a part of
# the GPU class default (A100, L40S, H100, H200). Never V100: the framework stops at import there
# ("cuDNN version 91501 is not compatible with devices with SM < 7.5").
#
# Install one time (login node or any node with internet), all in the data folder $IMV_DATA:
#   bash integrations/cosmos3/install_env.sh             # framework environment, see slurms/cosmos3_infer.sh
#   bash integrations/cosmos3/install_libero_env.sh      # simulator environment and LIBERO f78abd6 (MIT)
#   source integrations/cosmos3/env.sh
#   $COSMOS_PY integrations/cosmos3/fetch_assets.py libero_policy wan_vae       # 31.51 GB + 2.82 GB, no token
# This script writes the LIBERO configuration file ($COSMOS_ROOT/libero_config/config.yaml), so LIBERO asks no question.
# LIBERO and cosmos_framework are not installed in the simulator environment: PYTHONPATH points to the sources.
#
# Variables:
#   SUITE         libero_10 (default) | libero_spatial | libero_object | libero_goal. The public checkpoint is for libero_10.
#   TRIALS        trials for each task. Default 50 (LIBERO has 50 start states for each task)
#   SEED          seed of the simulator. Default 7, as in vla/libero_eval. The model card used the seeds 0, 1 and 2.
#   TASK_IDS      task ids, separated by spaces. Default "0 1 2 3 4 5 6 7 8 9".
#                 In an array job without TASK_IDS, array index i selects the tasks 2i and 2i+1.
#   NUM_ENVS      simulators in parallel for one task. Default 8 (docs/action_policy_libero_posttrain.md:127)
#   OUT_DIR       Default $COSMOS_ROOT/libero_eval/<job>. All jobs of one array share the directory of the array.
#   CHECKPOINT    Default $COSMOS_ROOT/checkpoints/cosmos3-nano-libero10-sft-exports/iter2000
#   WAN_VAE_PATH  the video tokenizer file. Default: the copy in $HF_HOME that fetch_assets.py wrote.
#                 The checkpoint stores a path of the NVIDIA training machine (below /home), so the server needs
#                 this override (docs/action_policy_libero_posttrain.md:98).
#   REFERENCE_MODEL  model file of the framework with the classes of the configuration sections. Default Cosmos3-Nano
#   SERVER_ARGS   more arguments for the server. Default empty.
#   TASK_TIMEOUT  seconds for the client call of one task. Default 5400. `timeout` stops a stalled client.
#   COSMOS_ROOT   Default $IMV_DATA/cosmos
# Outputs in OUT_DIR, with <tag> = <suite>_<job>:
#   task_<id>/summary.json   result file of the client for one task
#   episodes_<tag>.jsonl     one JSON line for each trial (suite, task_id, task, trial, success, steps, seconds, seed, ...)
#   run_<tag>.json           node, GPU, times, peak GPU memory, exit codes, commits
#   probe_<tag>.json         the measured wire protocol and the time for one action chunk
#   gpu_<tag>.csv            GPU memory, one sample each 15 s: seconds, total MiB in use, MiB of the server process
#   server_<tag>.log, client_<tag>_task<id>.log
# Copies of episodes_, run_ and probe_ go to integrations/cosmos3/results/ when all trials have no error.
#
# The server listens on 127.0.0.1 only. Its default is 0.0.0.0 without a password
# (cosmos_framework/scripts/action_policy_server_libero.py:497-498): other hosts could send requests.
# HF_HUB_OFFLINE=1 and UV_OFFLINE=1: the job downloads nothing.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
SUITE=${SUITE:-libero_10}
TRIALS=${TRIALS:-50}
SEED=${SEED:-7}
if [[ -z "${TASK_IDS:-}" && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    TASK_IDS="$((2 * SLURM_ARRAY_TASK_ID)) $((2 * SLURM_ARRAY_TASK_ID + 1))"
fi
TASK_IDS=${TASK_IDS:-"0 1 2 3 4 5 6 7 8 9"}
NUM_ENVS=${NUM_ENVS:-8}
SERVER_ARGS=${SERVER_ARGS:-}
REFERENCE_MODEL=${REFERENCE_MODEL:-Cosmos3-Nano}
TASK_TIMEOUT=${TASK_TIMEOUT:-5400}
JOB=${SLURM_JOB_ID:-local}
TAG=${SUITE}_${JOB}
# shellcheck source=integrations/cosmos3/env.sh
source "$REPO/integrations/cosmos3/env.sh"
OUT_DIR=${OUT_DIR:-$COSMOS_ROOT/libero_eval/${SLURM_ARRAY_JOB_ID:-$JOB}}
CHECKPOINT=${CHECKPOINT:-$COSMOS_ROOT/checkpoints/cosmos3-nano-libero10-sft-exports/iter2000}
STATS=$COSMOS_REPO/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json
WAN_VAE_PATH=${WAN_VAE_PATH:-$HF_HOME/hub/models--Wan-AI--Wan2.2-TI2V-5B/snapshots/921dbaf3f1674a56f47e83fb80a34bac8a8f203e/Wan2.2_VAE.pth}
LIBERO_PY=$COSMOS_ROOT/libero_venv/bin/python
LIBERO_SRC=$COSMOS_ROOT/LIBERO
SERVER_LOG=$OUT_DIR/server_$TAG.log
mkdir -p "$OUT_DIR" "$COSMOS_ROOT/libero_config" "$COSMOS_ROOT/libero_datasets"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export UV_OFFLINE=${UV_OFFLINE:-1}
export TORCHINDUCTOR_CACHE_DIR=$COSMOS_ROOT/cache/torchinductor_$JOB
export TRITON_CACHE_DIR=$COSMOS_ROOT/cache/triton_$JOB
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost

# LIBERO asks a question when it finds no configuration file (LIBERO libero/libero/__init__.py:65-71). Write it first.
LIBERO_PKG=$LIBERO_SRC/libero/libero
export LIBERO_CONFIG_PATH=$COSMOS_ROOT/libero_config
cat > "$LIBERO_CONFIG_PATH/config.yaml.$JOB" <<EOF
benchmark_root: $LIBERO_PKG
bddl_files: $LIBERO_PKG/bddl_files
init_states: $LIBERO_PKG/init_files
datasets: $COSMOS_ROOT/libero_datasets
assets: $LIBERO_PKG/assets
EOF
mv -f "$LIBERO_CONFIG_PATH/config.yaml.$JOB" "$LIBERO_CONFIG_PATH/config.yaml"   # atomic: parallel jobs write the same text

echo "[cosmos3_libero_eval] host $(hostname), job $JOB, suite $SUITE, tasks '$TASK_IDS', $TRIALS trials per task, seed $SEED, $NUM_ENVS simulators"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
COSMOS_COMMIT=$(git -C "$COSMOS_REPO" rev-parse HEAD)
LIBERO_COMMIT=$(git -C "$LIBERO_SRC" rev-parse HEAD)
echo "[cosmos3_libero_eval] cosmos-framework commit $COSMOS_COMMIT, LIBERO commit $LIBERO_COMMIT, checkpoint $CHECKPOINT"
[[ -f $WAN_VAE_PATH ]] || { echo "[cosmos3_libero_eval] no video tokenizer file: $WAN_VAE_PATH"; exit 1; }

SERVER_PID=""
MONITOR_PID=""
cleanup() {
    [[ -n "$MONITOR_PID" ]] && kill "$MONITOR_PID" 2>/dev/null
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null
        wait "$SERVER_PID" 2>/dev/null
    fi
    rm -rf "${TORCHINDUCTOR_CACHE_DIR:?}" "${TRITON_CACHE_DIR:?}"
}
trap cleanup EXIT

# 1. Policy server. A free port for each job: two jobs on one node do not collide.
# The arguments are the arguments of the model card of nvidia/cosmos3-nano-libero10-sft-exports, plus host and port.
# The stock server needs the gated repository nvidia/Cosmos-Guardrail1 at start and has no flag to skip it.
# Our launcher sets guardrails=False, as the upstream RoboLab server does (action_policy_server_robolab.py:485-493).
PORT=${PORT:-$("$COSMOS_PY" -I -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")}
T0=$(date +%s)
cd "$OUT_DIR" || exit 1
# The checkpoint was exported with framework commit c23e51f. Commit 1f17379 reads 12 newer configuration fields.
# integrations/cosmos3/compat_overrides.py prints one override with the class default for each of them.
mapfile -t COMPAT < <("$COSMOS_PY" "$REPO/integrations/cosmos3/compat_overrides.py" --checkpoint "$CHECKPOINT" \
    --reference "$REFERENCE_MODEL" --json "$OUT_DIR/compat_$TAG.json" 2> "$OUT_DIR/compat_$TAG.log" | grep '^model\.config\.')
tail -1 "$OUT_DIR/compat_$TAG.log"
echo "[cosmos3_libero_eval] ${#COMPAT[@]} compatibility overrides"
# shellcheck disable=SC2086
"$COSMOS_PY" "$REPO/integrations/cosmos3/libero_policy_server.py" \
    --checkpoint-path "$CHECKPOINT" --format-prompt-as-json True \
    --experiment-overrides "model.config.tokenizer.vae_path=$WAN_VAE_PATH" "${COMPAT[@]}" \
    --action-normalization quantile_rot --action-stats-path "$STATS" --raw-action-dim 10 --fps 20 \
    --host 127.0.0.1 --port "$PORT" --output-dir "$OUT_DIR/server_$TAG" $SERVER_ARGS > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "[cosmos3_libero_eval] server pid $SERVER_PID, port $PORT, log $SERVER_LOG"

# GPU memory log: seconds since start, MiB in use on the GPU, MiB of the server process.
(
    while true; do
        TOTAL=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        SERVER=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p="$SERVER_PID" '$1 == p {print $2}')
        echo "$(( $(date +%s) - T0 )),${TOTAL:-},${SERVER:-0}"
        sleep 15
    done
) > "$OUT_DIR/gpu_$TAG.csv" &
MONITOR_PID=$!

# 2. Wait until the server answers. It opens the port after the model is in memory. The limit is 30 minutes.
READY=0
for _ in $(seq 360); do
    if curl -sf --noproxy '*' -o /dev/null "http://127.0.0.1:$PORT/"; then READY=1; break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then break; fi
    sleep 5
done
T1=$(date +%s)
if [[ "$READY" != "1" ]]; then
    echo "[cosmos3_libero_eval] the server did not answer. Last lines of $SERVER_LOG:"
    tail -40 "$SERVER_LOG"
    exit 1
fi
echo "[cosmos3_libero_eval] server ready after $((T1 - T0)) s"

# 3. Probe: real requests. The first request of each batch size compiles the model, so the client meets a warm server.
BATCHES=$(seq -s ' ' 1 "$NUM_ENVS")
# shellcheck disable=SC2086
"$COSMOS_PY" -I "$REPO/integrations/cosmos3/policy_probe.py" --url "http://127.0.0.1:$PORT" --repeats 4 --batches $BATCHES \
    --json "$OUT_DIR/probe_$TAG.json"
PROBE_RC=$?
T2=$(date +%s)
echo "[cosmos3_libero_eval] probe exit code $PROBE_RC after $((T2 - T1)) s"

# 4. LIBERO client, one call for each task. EGL renders the two cameras on the GPU, without a display.
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export NUMBA_CACHE_DIR=$COSMOS_ROOT/cache/numba
CLIENT_RC=0
SUMMARIES=()
for TASK in $TASK_IDS; do
    TASK_DIR=$OUT_DIR/task_$TASK
    if [[ -f $TASK_DIR/summary.json ]]; then
        echo "[cosmos3_libero_eval] task $TASK: summary.json exists, skipped"
        SUMMARIES+=("$TASK_DIR/summary.json")
        continue
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[cosmos3_libero_eval] the server stopped before task $TASK. Last lines of $SERVER_LOG:"
        tail -30 "$SERVER_LOG"
        CLIENT_RC=3
        break
    fi
    TS=$(date +%s)
    PYTHONPATH=$COSMOS_REPO:$LIBERO_SRC timeout --kill-after=60 "$TASK_TIMEOUT" "$LIBERO_PY" \
        "$COSMOS_REPO/cosmos_framework/simulation/libero/closed_loop_eval.py" \
        --server_url "http://127.0.0.1:$PORT" --task_suite "$SUITE" --task_ids "$TASK" \
        --num_trials_per_task "$TRIALS" --num_envs "$NUM_ENVS" --seed "$SEED" \
        --camera agentview,wrist --image_size 256 \
        --action_space frame_wise_relative --rotation_space 6d --action_dim 10 \
        --timeout 900 --wait_timeout 120 --output_dir "$TASK_DIR" > "$OUT_DIR/client_${TAG}_task$TASK.log" 2>&1
    RC=$?
    echo "[cosmos3_libero_eval] task $TASK: client exit code $RC after $(( $(date +%s) - TS )) s: $(grep -E '^Task [0-9]+ summary' "$OUT_DIR/client_${TAG}_task$TASK.log" | tail -1)"
    if [[ $RC -ne 0 || ! -f $TASK_DIR/summary.json ]]; then
        CLIENT_RC=${RC:-1}
        [[ $CLIENT_RC -eq 0 ]] && CLIENT_RC=1
        tail -15 "$OUT_DIR/client_${TAG}_task$TASK.log"
        continue
    fi
    SUMMARIES+=("$TASK_DIR/summary.json")
done
T3=$(date +%s)
echo "[cosmos3_libero_eval] client done after $((T3 - T2)) s, exit code $CLIENT_RC"

# 5. One JSON line for each trial. Exit code 2 = a trial has an error text (for example a server error).
CONVERT_RC=1
if [[ ${#SUMMARIES[@]} -gt 0 ]]; then
    "$COSMOS_PY" -I "$REPO/integrations/cosmos3/libero_report.py" convert --suite "$SUITE" --seed "$SEED" --job "$JOB" \
        --host "$(hostname)" --out "$OUT_DIR/episodes_$TAG.jsonl" "${SUMMARIES[@]}"
    CONVERT_RC=$?
fi

# 6. Stop the server and the memory log, then write the run summary.
kill -0 "$SERVER_PID" 2>/dev/null; SERVER_ALIVE=$?
kill "$MONITOR_PID" 2>/dev/null
PEAK_TOTAL=$(awk -F, '$2 > m {m = $2} END {print m + 0}' "$OUT_DIR/gpu_$TAG.csv")
PEAK_SERVER=$(awk -F, '$3 > m {m = $3} END {print m + 0}' "$OUT_DIR/gpu_$TAG.csv")
cat > "$OUT_DIR/run_$TAG.json" <<EOF
{
 "suite": "$SUITE", "job": "$JOB", "host": "$(hostname)", "gpu": "$GPU_NAME", "gpu_memory_total_mib": $GPU_TOTAL,
 "trials_per_task": $TRIALS, "seed": $SEED, "task_ids": "$TASK_IDS", "num_envs": $NUM_ENVS,
 "checkpoint": "$CHECKPOINT", "cosmos_framework_commit": "$COSMOS_COMMIT", "libero_commit": "$LIBERO_COMMIT",
 "server_ready_seconds": $((T1 - T0)), "probe_seconds": $((T2 - T1)), "client_seconds": $((T3 - T2)), "wall_seconds": $((T3 - T0)),
 "gpu_peak_total_mib": $PEAK_TOTAL, "gpu_peak_server_mib": $PEAK_SERVER,
 "probe_exit_code": $PROBE_RC, "client_exit_code": $CLIENT_RC, "convert_exit_code": $CONVERT_RC,
 "server_alive_at_end": $([[ "$SERVER_ALIVE" == "0" ]] && echo true || echo false),
 "episode_file": "episodes_$TAG.jsonl"
}
EOF
cat "$OUT_DIR/run_$TAG.json"
if [[ $CONVERT_RC -eq 0 && $CLIENT_RC -eq 0 ]]; then
    mkdir -p "$REPO/integrations/cosmos3/results"
    cp "$OUT_DIR/episodes_$TAG.jsonl" "$OUT_DIR/run_$TAG.json" "$OUT_DIR/probe_$TAG.json" "$REPO/integrations/cosmos3/results/"
fi
echo "[cosmos3_libero_eval] submodule: $(git -C "$COSMOS_REPO" status --porcelain --ignored | wc -l) changed, new or ignored files (must be 0)"
echo "[cosmos3_libero_eval] done"
exit $(( CLIENT_RC != 0 || CONVERT_RC != 0 ))
