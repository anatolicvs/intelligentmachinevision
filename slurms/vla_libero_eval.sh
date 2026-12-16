#!/bin/bash
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=vla_libero_eval
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Lesson E (vla/libero_eval/README.md): the openpi checkpoint pi05_libero on one LIBERO task suite, on a GPU node.
#   1. start the openpi policy server (JAX, openpi environment): vla/tools/libero_policy_server.py,
#   2. wait until the server answers on /healthz,
#   3. run the LIBERO client (MuJoCo with EGL, Python 3.8 environment): vla/tools/libero_eval_client.py,
#   4. stop the server, write the run summary.
# One job is one task suite. Submit from the repository root:
#
#   tools/submit.sh slurms/vla_libero_eval.sh                                    # libero_spatial, 10 tasks x 50 trials
#   tools/submit.sh --export=ALL,SUITE=libero_10 slurms/vla_libero_eval.sh
#   tools/submit.sh --array=0-3 slurms/vla_libero_eval.sh                        # spatial, object, goal, 10 in 4 jobs
#   tools/submit.sh --time=00:40:00 --export=ALL,TASK_IDS=0-1,TRIALS=2,OUT_DIR=$IMV_DATA/openpi/libero_eval/smoke \
#       slurms/vla_libero_eval.sh                                                # smoke run: 2 tasks x 2 trials
#
# The smoke run reads IMV_DATA: run "source tools/env.sh" in your shell first.
# Then: pixi run --frozen python vla/tools/libero_eval_report.py
#
# Never V100: jax 0.5.3 with CUDA 12 and a 12 GB checkpoint need a newer GPU, and EGL failed on the V100 nodes.
#
# Install one time (login node or any node with internet), from the repository root, all in the data folder $IMV_DATA.
# openpi and its environment: see slurms/vla_openpi_check.sh. Then:
#   source tools/env.sh                    # pixi and IMV_DATA from your site file
#   D=$IMV_DATA/openpi
#   git -C third_party/openpi submodule update --init third_party/libero          # LIBERO f78abd6, MIT
#   cd third_party/openpi
#   export UV_CACHE_DIR=$D/uv_cache UV_PYTHON_INSTALL_DIR=$D/uv_python UV_PYTHON_PREFERENCE=only-managed
#   pixi exec uv venv --python 3.8 $D/libero_venv
#   pixi exec uv pip sync --python $D/libero_venv/bin/python examples/libero/requirements.txt \
#     third_party/libero/requirements.txt packages/openpi-client/pyproject.toml \
#     --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
#   cd -
#   pixi run --frozen python -I vla/tools/openpi_fetch_checkpoint.py pi05_libero   # 12.44 GB
# This script writes the LIBERO configuration file ($D/libero_config/config.yaml), so LIBERO asks no question.
# LIBERO and openpi-client are not installed: PYTHONPATH points to the sources, the openpi tree stays clean.
#
# Variables:
#   SUITE        libero_spatial (default) | libero_object | libero_goal | libero_10.
#                In an array job without SUITE, the array index 0..3 selects the suite in that order.
#   TRIALS       trials for each task. Default 50 (LIBERO has 50 start states for each task)
#   SEED         environment seed. Default 7 (openpi examples/libero/main.py:45)
#   OUT_DIR      output directory. Default vla/libero_eval/episodes
#   TASK_IDS     for example "0-1" or "0,3,7". Default: all 10 tasks of the suite
#   VIDEOS       failures (default) | all | none. Videos go to $OPENPI_ROOT/libero_eval/videos/<job>
#   OPENPI_ROOT  Default $IMV_DATA/openpi
#   CONFIG, CHECKPOINT   openpi config name and checkpoint directory. Default pi05_libero
#   SERVER_ARGS  more options for vla/tools/libero_policy_server.py, for example "--norm zscore"
# Outputs in OUT_DIR, with <tag> = <suite>_<job>:
#   episodes_<tag>.jsonl   one JSON line for each episode (suite, task_id, task, trial, success, steps, seconds, seed, ...)
#   run_<tag>.json         node, GPU, times, peak GPU memory, exit codes, commits
#   gpu_<tag>.csv          GPU memory, one sample each 15 s: seconds, total MiB in use, MiB of the server process
# Server log: $OPENPI_ROOT/logs/libero_server_<job>.log

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
OPENPI_ROOT=${OPENPI_ROOT:-$IMV_DATA/openpi}
ALL_SUITES=(libero_spatial libero_object libero_goal libero_10)
SUITE=${SUITE:-${ALL_SUITES[${SLURM_ARRAY_TASK_ID:-0}]}}
TRIALS=${TRIALS:-50}
SEED=${SEED:-7}
OUT_DIR=${OUT_DIR:-$REPO/vla/libero_eval/episodes}
TASK_IDS=${TASK_IDS:-}
VIDEOS=${VIDEOS:-failures}
CONFIG=${CONFIG:-pi05_libero}
CHECKPOINT=${CHECKPOINT:-$OPENPI_ROOT/checkpoints/$CONFIG}
SERVER_ARGS=${SERVER_ARGS:-}
PY=$OPENPI_ROOT/venv/bin/python
LIBERO_PY=$OPENPI_ROOT/libero_venv/bin/python
JOB=${SLURM_JOB_ID:-local}
TAG=${SUITE}_${JOB}
LIBERO_SRC=$OPENPI_ROOT/repo/third_party/libero
SERVER_LOG=$OPENPI_ROOT/logs/libero_server_${JOB}.log
VIDEO_DIR=$OPENPI_ROOT/libero_eval/videos/$JOB

mkdir -p "$OPENPI_ROOT/cache" "$OPENPI_ROOT/logs" "$OPENPI_ROOT/libero_config" "$OPENPI_ROOT/libero_datasets" "$OUT_DIR"
chmod 750 "$OPENPI_ROOT/cache"
export OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data
export HF_HOME=$OPENPI_ROOT/hf_home
export HF_LEROBOT_HOME=$OPENPI_ROOT/hf_home/lerobot
export XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_openpi
export WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX takes GPU memory as needed, so the reported memory is the real use
export TOKENIZERS_PARALLELISM=false
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost

# LIBERO asks "Do you want to specify a custom path for the dataset folder?" when it finds no configuration file
# (third_party/openpi/third_party/libero/libero/libero/__init__.py:65-71). Write the file first, as the openpi
# Dockerfile does (examples/libero/Dockerfile:50-57).
LIBERO_PKG=$LIBERO_SRC/libero/libero
export LIBERO_CONFIG_PATH=$OPENPI_ROOT/libero_config
cat > "$LIBERO_CONFIG_PATH/config.yaml.$JOB" <<EOF
benchmark_root: $LIBERO_PKG
bddl_files: $LIBERO_PKG/bddl_files
init_states: $LIBERO_PKG/init_files
datasets: $OPENPI_ROOT/libero_datasets
assets: $LIBERO_PKG/assets
EOF
mv -f "$LIBERO_CONFIG_PATH/config.yaml.$JOB" "$LIBERO_CONFIG_PATH/config.yaml"   # atomic: parallel jobs write the same text

echo "[vla_libero_eval] host $(hostname), job $JOB, suite $SUITE, tasks '${TASK_IDS:-all}', $TRIALS trials per task, seed $SEED"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
OPENPI_COMMIT=$(git -C "$OPENPI_ROOT/repo" rev-parse HEAD)
LIBERO_COMMIT=$(git -C "$LIBERO_SRC" rev-parse HEAD)
echo "[vla_libero_eval] openpi commit $OPENPI_COMMIT, LIBERO commit $LIBERO_COMMIT, checkpoint $CHECKPOINT"

SERVER_PID=""
MONITOR_PID=""
cleanup() {
    [[ -n "$MONITOR_PID" ]] && kill "$MONITOR_PID" 2>/dev/null
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null
        wait "$SERVER_PID" 2>/dev/null
    fi
}
trap cleanup EXIT

# 1. Policy server. A free port for each job: two jobs on one node do not collide.
# vla/tools/libero_policy_server.py makes the calls of openpi scripts/serve_policy.py, but listens on 127.0.0.1 only.
PORT=${PORT:-$("$PY" -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")}
T0=$(date +%s)
# shellcheck disable=SC2086
"$PY" "$REPO/vla/tools/libero_policy_server.py" --config "$CONFIG" --dir "$CHECKPOINT" --port "$PORT" $SERVER_ARGS > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "[vla_libero_eval] server pid $SERVER_PID, port $PORT, log $SERVER_LOG"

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

# 2. Wait until the server answers (websocket_policy_server.py:86-88 serves /healthz). The limit is 20 minutes.
READY=0
for _ in $(seq 240); do
    if curl -sf --noproxy '*' -o /dev/null "http://127.0.0.1:$PORT/healthz"; then READY=1; break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then break; fi
    sleep 5
done
T1=$(date +%s)
if [[ "$READY" != "1" ]]; then
    echo "[vla_libero_eval] the server did not answer. Last lines of $SERVER_LOG:"
    tail -30 "$SERVER_LOG"
    exit 1
fi
echo "[vla_libero_eval] server ready after $((T1 - T0)) s"

# 3. LIBERO client. EGL renders the two cameras on the GPU, without a display.
cd "$REPO"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH=$OPENPI_ROOT/repo/packages/openpi-client/src:$LIBERO_SRC
export PYTHONPYCACHEPREFIX=$OPENPI_ROOT/cache/pycache_libero   # no __pycache__ in the source trees
export NUMBA_CACHE_DIR=$OPENPI_ROOT/cache/numba
"$LIBERO_PY" vla/tools/libero_eval_client.py --suite "$SUITE" --task-ids "$TASK_IDS" --trials "$TRIALS" --seed "$SEED" \
    --port "$PORT" --out "$OUT_DIR/episodes_$TAG.jsonl" --videos "$VIDEOS" --video-dir "$VIDEO_DIR"
CLIENT_RC=$?
T2=$(date +%s)
echo "[vla_libero_eval] client exit code $CLIENT_RC after $((T2 - T1)) s"

# 4. Stop the server and the memory log, then write the run summary.
kill -0 "$SERVER_PID" 2>/dev/null; SERVER_ALIVE=$?
cleanup
PEAK_TOTAL=$(awk -F, '$2 > m {m = $2} END {print m + 0}' "$OUT_DIR/gpu_$TAG.csv")
PEAK_SERVER=$(awk -F, '$3 > m {m = $3} END {print m + 0}' "$OUT_DIR/gpu_$TAG.csv")
cat > "$OUT_DIR/run_$TAG.json" <<EOF
{
 "suite": "$SUITE", "job": "$JOB", "host": "$(hostname)", "gpu": "$GPU_NAME", "gpu_memory_total_mib": $GPU_TOTAL,
 "trials_per_task": $TRIALS, "seed": $SEED, "task_ids": "${TASK_IDS:-all}",
 "config": "$CONFIG", "server_args": "$SERVER_ARGS", "checkpoint": "$CHECKPOINT", "openpi_commit": "$OPENPI_COMMIT", "libero_commit": "$LIBERO_COMMIT",
 "server_ready_seconds": $((T1 - T0)), "client_seconds": $((T2 - T1)), "wall_seconds": $((T2 - T0)),
 "gpu_peak_total_mib": $PEAK_TOTAL, "gpu_peak_server_mib": $PEAK_SERVER,
 "client_exit_code": $CLIENT_RC, "server_alive_at_end": $([[ "$SERVER_ALIVE" == "0" ]] && echo true || echo false),
 "episode_file": "episodes_$TAG.jsonl"
}
EOF
cat "$OUT_DIR/run_$TAG.json"
echo "[vla_libero_eval] done"
exit "$CLIENT_RC"
