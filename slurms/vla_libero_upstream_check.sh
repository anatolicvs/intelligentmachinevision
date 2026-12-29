#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=vla_libero_upstream_check
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Lesson E (vla/libero_eval/README.md), protocol check: does our client run the same trial as openpi's own script?
# For each task suite, with 1 trial for each task:
#   1. fresh policy server, then the unchanged openpi examples/libero/main.py. It writes one video for each task.
#   2. fresh policy server, then our vla/tools/libero_eval_client.py. It writes one JSON line for each task.
#   3. fresh policy server, then our client again: how much do two runs of the same client differ?
#   4. compare for each task: result (success or failure) and number of policy steps (video frames against "steps").
# Before step 1 it runs vla/tools/libero_sim_determinism.py two times: the simulator alone, with a fixed action list.
# Equal hashes mean that the simulator and the renderer are deterministic.
# Result of jobs 26017355 and 26017373: the simulator states are equal, the camera images are not.
# A fresh server for each run: the policy noise starts from the same key (openpi src/openpi/policies/policy.py:65),
# so the runs get the same noise if they send the same requests.
# Step 3 is the yardstick. Job 26016480 (without step 3) gave the same result in 40 of 40 tasks, but the same step
# count in only 5 of 40. Two jobs of our own client differ in the same way, so the runs are not deterministic.
# Submit from the repository root:
#
#   sbatch slurms/vla_libero_upstream_check.sh
#   sbatch --export=ALL,SUITES="libero_spatial" slurms/vla_libero_upstream_check.sh
#
# Install: see slurms/vla_libero_eval.sh.
#
# Variables:
#   SUITES       Default "libero_spatial libero_object libero_goal libero_10"
#   SEED         Default 7
#   HASHSEED     Default empty. A number sets PYTHONHASHSEED for every process (clients, policy servers, simulator
#                runs): a test for one possible cause of the differences (Python changes the order of its sets
#                from process to process).
#   XLA_DETERMINISTIC  Default 0. 1 starts the policy server with XLA_FLAGS=--xla_gpu_deterministic_ops=true:
#                a test for a second possible cause (the GPU library selects its algorithms for each process).
#   CONFIG       openpi training config of the policy. Default pi05_libero
#   CHECKPOINT   Default $OPENPI_ROOT/checkpoints/$CONFIG
#   OUT          result file. Default vla/figures/libero/upstream_check.json
#   OPENPI_ROOT  Default $IMV_DATA/openpi
# Outputs: $OUT; work files in $OPENPI_ROOT/libero_eval/upstream_check/<job>/

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
OPENPI_ROOT=${OPENPI_ROOT:-$IMV_DATA/openpi}
SUITES=${SUITES:-"libero_spatial libero_object libero_goal libero_10"}
SEED=${SEED:-7}
HASHSEED=${HASHSEED:-}
XLA_DETERMINISTIC=${XLA_DETERMINISTIC:-0}
OUT=${OUT:-$REPO/vla/figures/libero/upstream_check.json}
CONFIG=${CONFIG:-pi05_libero}
CHECKPOINT=${CHECKPOINT:-$OPENPI_ROOT/checkpoints/$CONFIG}
PY=$OPENPI_ROOT/venv/bin/python
LIBERO_PY=$OPENPI_ROOT/libero_venv/bin/python
JOB=${SLURM_JOB_ID:-local}
LIBERO_SRC=$OPENPI_ROOT/repo/third_party/libero
WORK=$OPENPI_ROOT/libero_eval/upstream_check/$JOB

mkdir -p "$OPENPI_ROOT/cache" "$OPENPI_ROOT/logs" "$OPENPI_ROOT/libero_config" "$OPENPI_ROOT/libero_datasets" "$WORK"
chmod 750 "$OPENPI_ROOT/cache"
export OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data
export HF_HOME=$OPENPI_ROOT/hf_home
export HF_LEROBOT_HOME=$OPENPI_ROOT/hf_home/lerobot
export XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_openpi
export WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TOKENIZERS_PARALLELISM=false
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
LIBERO_PKG=$LIBERO_SRC/libero/libero
export LIBERO_CONFIG_PATH=$OPENPI_ROOT/libero_config
cat > "$LIBERO_CONFIG_PATH/config.yaml.$JOB" <<EOF
benchmark_root: $LIBERO_PKG
bddl_files: $LIBERO_PKG/bddl_files
init_states: $LIBERO_PKG/init_files
datasets: $OPENPI_ROOT/libero_datasets
assets: $LIBERO_PKG/assets
EOF
mv -f "$LIBERO_CONFIG_PATH/config.yaml.$JOB" "$LIBERO_CONFIG_PATH/config.yaml"

echo "[vla_libero_upstream_check] host $(hostname), job $JOB, suites $SUITES, seed $SEED, PYTHONHASHSEED '${HASHSEED:-random}', XLA_DETERMINISTIC $XLA_DETERMINISTIC"
if [[ "$XLA_DETERMINISTIC" == "1" ]]; then export XLA_FLAGS="--xla_gpu_deterministic_ops=true"; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

SERVER_PID=""
stop_server() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null
        wait "$SERVER_PID" 2>/dev/null
    fi
    SERVER_PID=""
}
trap stop_server EXIT

start_server() {   # sets PORT and SERVER_PID; returns 1 if the server does not answer in 20 minutes
    PORT=$("$PY" -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
    "$PY" "$REPO/vla/tools/libero_policy_server.py" --config "$CONFIG" --dir "$CHECKPOINT" --port "$PORT" \
        >> "$OPENPI_ROOT/logs/libero_server_${JOB}.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 240); do
        if curl -sf --noproxy '*' -o /dev/null "http://127.0.0.1:$PORT/healthz"; then return 0; fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then return 1; fi
        sleep 5
    done
    return 1
}

cd "$REPO"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH=$OPENPI_ROOT/repo/packages/openpi-client/src:$LIBERO_SRC
export PYTHONPYCACHEPREFIX=$OPENPI_ROOT/cache/pycache_libero
export NUMBA_CACHE_DIR=$OPENPI_ROOT/cache/numba
if [[ -n "$HASHSEED" ]]; then export PYTHONHASHSEED=$HASHSEED; fi

# 0. The simulator alone, two processes, the same fixed actions.
for RUN in 1 2; do
    "$LIBERO_PY" vla/tools/libero_sim_determinism.py --seed "$SEED" --images-out "$WORK/sim_$RUN.npz" \
        2> "$WORK/sim_$RUN.log" | tail -1 > "$WORK/sim_$RUN.json"
    echo "[vla_libero_upstream_check] simulator run $RUN: $(cat "$WORK/sim_$RUN.json")"
done

for SUITE in $SUITES; do
    # 1. openpi's own client, unchanged.
    start_server || { echo "[vla_libero_upstream_check] no server"; exit 1; }
    "$LIBERO_PY" "$OPENPI_ROOT/repo/examples/libero/main.py" --args.host 127.0.0.1 --args.port "$PORT" \
        --args.task-suite-name "$SUITE" --args.num-trials-per-task 1 --args.seed "$SEED" \
        --args.video-out-path "$WORK/upstream_$SUITE" > "$WORK/upstream_$SUITE.log" 2>&1
    echo "[vla_libero_upstream_check] $SUITE: openpi main.py exit code $?"
    stop_server
    # 2. and 3. Our client, two times.
    for RUN in 1 2; do
        start_server || { echo "[vla_libero_upstream_check] no server"; exit 1; }
        rm -f "$WORK/ours${RUN}_$SUITE.jsonl"
        "$LIBERO_PY" vla/tools/libero_eval_client.py --suite "$SUITE" --trials 1 --seed "$SEED" --port "$PORT" \
            --out "$WORK/ours${RUN}_$SUITE.jsonl" > "$WORK/ours${RUN}_$SUITE.log" 2>&1
        echo "[vla_libero_upstream_check] $SUITE: our client, run $RUN, exit code $?"
        stop_server
    done
done

# 4. Compare task by task. A video of openpi has one frame for each policy step (examples/libero/main.py:125).
mkdir -p "$(dirname "$OUT")"
# shellcheck disable=SC2086
"$LIBERO_PY" -I - "$WORK" "$OUT" "$JOB" "$(hostname)" "$SEED" "${HASHSEED:-random}" "$XLA_DETERMINISTIC" $SUITES <<'EOF'
import json
import sys
from pathlib import Path

import imageio

work, out, job, host, seed, hashseed = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
xla_deterministic, suites = sys.argv[7] == "1", sys.argv[8:]
rows = []
for suite in suites:
    second = {json.loads(line)["task_id"]: json.loads(line) for line in (work / f"ours2_{suite}.jsonl").read_text().splitlines()}
    for line in (work / f"ours1_{suite}.jsonl").read_text().splitlines():
        ours = json.loads(line)
        again = second[ours["task_id"]]
        videos = sorted((work / f"upstream_{suite}").glob(f"rollout_{ours['task'].replace(' ', '_')}_*.mp4"))
        row = {"suite": suite, "task_id": ours["task_id"], "task": ours["task"],
               "openpi_success": videos[0].stem.endswith("_success") if len(videos) == 1 else None,
               "openpi_steps": imageio.get_reader(str(videos[0])).count_frames() if len(videos) == 1 else None,
               "ours_success": ours["success"], "ours_steps": ours["steps"], "ours2_success": again["success"], "ours2_steps": again["steps"]}
        rows.append(row)
        print(f"{suite:15s} task {row['task_id']}: openpi {row['openpi_success']} {row['openpi_steps']} | ours {row['ours_success']} {row['ours_steps']} | "
              f"ours again {row['ours2_success']} {row['ours2_steps']}")


def count(a, b):
    """Tasks with the same result, tasks with the same result and step count, mean absolute step difference."""
    same_result = sum(r[f"{a}_success"] == r[f"{b}_success"] for r in rows)
    same_steps = sum(r[f"{a}_success"] == r[f"{b}_success"] and r[f"{a}_steps"] == r[f"{b}_steps"] for r in rows)
    gaps = [abs(r[f"{a}_steps"] - r[f"{b}_steps"]) for r in rows if r[f"{a}_steps"] is not None and r[f"{b}_steps"] is not None]
    return {"same_result": same_result, "same_result_and_steps": same_steps, "mean_step_difference": round(sum(gaps) / len(gaps), 2)}


import numpy as np  # noqa: E402

sim = [json.loads((work / f"sim_{run}.json").read_text())["hash_after_step"] for run in (1, 2)]
pictures = [np.load(work / f"sim_{run}.npz") for run in (1, 2)]
image_gaps = {}
for key in pictures[0].files:   # the same scene in the two processes: each difference comes from the renderer
    gap = np.abs(pictures[0][key].astype(int) - pictures[1][key].astype(int))
    image_gaps[key] = {"values": int(gap.size), "different_values": int((gap > 0).sum()), "largest_difference": int(gap.max())}
result = {"job": job, "host": host, "seed": seed, "pythonhashseed": hashseed, "xla_gpu_deterministic_ops": xla_deterministic,
          "simulator_alone": {"same_states": all(sim[0][k]["states"] == sim[1][k]["states"] for k in sim[0]),
                              "same_images": all(sim[0][k]["images"] == sim[1][k]["images"] for k in sim[0]),
                              "image_differences": image_gaps, "hash_after_step": sim},
          "trials_per_task": 1, "tasks": len(rows),
          "openpi_against_ours": count("openpi", "ours"), "ours_against_ours_again": count("ours", "ours2"),
          "openpi_against_ours_again": count("openpi", "ours2"),
          "mean_steps": {key: round(sum(r[f"{key}_steps"] for r in rows) / len(rows), 1) for key in ("openpi", "ours", "ours2")},
          "successes": {key: sum(bool(r[f"{key}_success"]) for r in rows) for key in ("openpi", "ours", "ours2")}, "rows": rows}
out.write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=1))
EOF
echo "[vla_libero_upstream_check] done"
