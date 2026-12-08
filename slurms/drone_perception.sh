#!/bin/bash
#SBATCH --time=0-05:00:00
#SBATCH --nodes=1
# imv-gpu: default  # any GPU with 16 GB or more and compute capability 7.5 or newer; uses all GPUs of the node
#SBATCH --job-name=drone_perception
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The perception lesson of the drone course (integrations/drone_mujoco/perception/README.md). Submit from the
# repository root:
#
#   tools/submit.sh slurms/drone_perception.sh
#   tools/submit.sh --export=ALL,STAGES="data bench train export",SET=more,TRAIN_SIZE=64000 slurms/drone_perception.sh
#   tools/submit.sh --export=ALL,STAGES="data train",SET=near,USE_MPS=1 slurms/drone_perception.sh
#
# Install one time (internet): bash integrations/drone_mujoco/perception/install_env.sh
#
# Stages (each skips work whose output exists):
#   data      domain-randomized keypoint data, all CPU cores (MuJoCo EGL renders)
#   cv        parts 1 to 5: camera model, calibration, features, gate pose (CPU, process pools)
#   bench     throughput and memory of 1 to 10 training processes per GPU, without and with CUDA MPS;
#             the train stage then uses the setting with the highest throughput
#   train     the keypoint sweep: SLOTS processes on each GPU, next to the cv stage on the CPU cores
#   baseline  the classical detector on the keypoint test splits (CPU)
#   export    ONNX of the network with the lowest validation error among the 16000-sample runs
#
# The job gets the whole node. $R/gpu_util.csv records the use of each GPU every 30 s.
#
# Settings:
#   STAGES   Default "data cv train baseline export"
#   RUN      run folder under $IMV_DATA/drone_mujoco/perception/runs. Default: the job id
#   SLOTS    training processes per GPU. Default 3, or the best setting of the bench stage
#   SET      configuration set: main (64 runs), more (size group: 64000 images, seeds 3 and 4) or near
#            (near-distractor fix, 5 seeds; more seeds for the other groups)
#   USE_MPS  1: start CUDA MPS for the train stage when the bench stage does not run. Default 0
#   TRAIN_SIZE  images in the train split. Default 16000

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
ROOT=$IMV_DATA/drone_mujoco/perception
PY=$ROOT/venv/bin/python
STAGES=${STAGES:-data cv train baseline export}
RUN=${RUN:-${SLURM_JOB_ID:-manual}}
SLOTS=${SLOTS:-3}
SET=${SET:-main}
USE_MPS=${USE_MPS:-0}
TRAIN_SIZE=${TRAIN_SIZE:-16000}
MPS=off
R=$ROOT/runs/$RUN
DATA=$ROOT/data
mkdir -p "$R" "$DATA" || exit 1

export PYTHONNOUSERSITE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TORCH_HOME=$ROOT/torch_home
# forked workers: one BLAS thread each (environment.md "Worker pools")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
export PYTHONPATH=$REPO
NCPU=$(env -u OMP_NUM_THREADS nproc)  # nproc obeys OMP_NUM_THREADS, so drop it here
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU")
has() { [[ " $STAGES " == *" $1 "* ]]; }
step() { echo "[drone_perception] $(date +%H:%M:%S) $*"; }
step "job ${SLURM_JOB_ID:-manual} node $(hostname) cpus $NCPU gpus $NGPU stages: $STAGES run: $R"
nvidia-smi -L
[[ -x $PY ]] || { echo "missing $PY: run install_env.sh" >&2; exit 1; }
if (( NGPU > 0 )); then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 30 \
        >> "$R/gpu_util.csv" 2> /dev/null &
    SMI=$!
fi
T0=$(date +%s)
rc=0

if has data; then
    step "data: keypoint splits with $NCPU workers"
    "$PY" -m integrations.drone_mujoco.perception.train_keypoints data --data "$DATA" --workers "$NCPU" \
        --train-size "$TRAIN_SIZE" --set "$SET" > "$R/data.log" 2>&1 || { echo "data FAILED" >&2; tail -20 "$R/data.log"; exit 1; }
    cat "$R/data.log"
    # the first 16000 samples of a larger train split must have the labels of the 16000-image split of earlier
    # runs; the pixels may differ by a few grey levels when another GPU type renders them
    "$PY" - "$DATA" "$TRAIN_SIZE" <<'EOF' | tee "$R/data_identity.txt"
import sys, pathlib, numpy as np
d, n = pathlib.Path(sys.argv[1]), int(sys.argv[2])
a, b = d / "train_16000_procedural.npz", d / f"train_{n}_procedural.npz"
if n != 16000 and a.exists() and b.exists():
    x, y = np.load(a), np.load(b)
    print("first 16000 labels equal:", all(np.array_equal(x[k], y[k][:16000]) for k in ("corners", "R", "hue")))
    dif = np.abs(x["images"][:2000].astype(np.int16) - y["images"][:2000].astype(np.int16))
    print("first 2000 images: share of values that differ %.5f, max difference %d grey levels" % ((dif > 0).mean(), dif.max()))
EOF
fi

start_mps() {  # CUDA MPS lets the processes of one GPU run their kernels at the same time
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_${SLURM_JOB_ID:-$$} CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_${SLURM_JOB_ID:-$$}
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d && MPS=on
}
stop_mps() {
    [[ $MPS == on ]] && echo quit | nvidia-cuda-mps-control
    MPS=off
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
}

if has bench && (( NGPU > 0 )); then
    mkdir -p "$R/bench"
    for setting in 1:off 3:off 6:off 10:off 3:on 6:on 10:on; do
        n=${setting%%:*}; want=${setting##*:}
        [[ $want == on && $MPS == off ]] && { start_mps || { echo "MPS failed to start"; continue; }; }
        [[ $want == off ]] && stop_mps
        step "bench: $n processes per GPU, MPS $MPS"
        nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -l 2 \
            > "$R/bench/mem_${n}_${MPS}.csv" 2> /dev/null &
        MEM=$!
        BP=()
        for ((k = 0; k < n * NGPU; k++)); do
            CUDA_VISIBLE_DEVICES=$((k % NGPU)) OMP_NUM_THREADS=2 "$PY" -m integrations.drone_mujoco.perception.train_keypoints \
                bench --data "$DATA" --train-size "$TRAIN_SIZE" --shard "$k" --steps 300 > "$R/bench/log_${n}_${MPS}_$k.txt" 2>&1 &
            BP+=($!)
        done
        for p in "${BP[@]}"; do wait "$p"; done
        kill "$MEM" 2> /dev/null
    done
    stop_mps
    BESTSET=$("$PY" -m integrations.drone_mujoco.perception.train_keypoints bench-summary --out "$R/bench" \
        --nshards "$NGPU")
    SLOTS=${BESTSET% *}
    [[ ${BESTSET#* } == on ]] && start_mps
    step "bench: train with $SLOTS processes per GPU, MPS $MPS"
    cat "$R/bench/summary.txt"
fi


PIDS=()
if has train && ! has bench && [[ $USE_MPS == 1 ]] && (( NGPU > 0 )); then
    start_mps
fi
if has train && (( NGPU > 0 )); then
    N=$((NGPU * SLOTS))
    step "train: $N workers on $NGPU GPUs, MPS $MPS"
    for ((k = 0; k < N; k++)); do
        CUDA_VISIBLE_DEVICES=$((k % NGPU)) OMP_NUM_THREADS=2 "$PY" -m integrations.drone_mujoco.perception.train_keypoints \
            worker --data "$DATA" --out "$R/sweep" --shard "$k" --nshards "$N" --set "$SET" --train-size "$TRAIN_SIZE" \
            > "$R/train_$k.log" 2>&1 &
        PIDS+=($!)
    done
fi

# CPU stages beside the GPU workers: half the cores for the cv stage, the rest for the baseline and the workers
if has cv; then
    W=$(( NCPU / 2 > 1 ? NCPU / 2 : 1 ))
    step "cv: parts 1 to 5 with $W workers"
    for part in exp_geometry calibration features gate_pose; do
        s=$(date +%s)
        if [[ $part == exp_geometry ]]; then
            "$PY" -m integrations.drone_mujoco.perception.$part --out "$R/cv" > "$R/cv_$part.log" 2>&1 || rc=1
        else
            "$PY" -m integrations.drone_mujoco.perception.$part --out "$R/cv" --workers "$W" > "$R/cv_$part.log" 2>&1 || rc=1
        fi
        step "cv $part: exit $rc, $(( $(date +%s) - s )) s"
    done
fi
if has baseline; then
    step "baseline: classical detector on the keypoint test splits"
    "$PY" -m integrations.drone_mujoco.perception.train_keypoints baseline --data "$DATA" --out "$R/sweep" \
        > "$R/baseline.log" 2>&1 || rc=1
fi
for p in "${PIDS[@]}"; do
    wait "$p" || rc=1
done
step "train: all workers done (rc $rc)"
stop_mps
grep -h "worker" "$R"/train_*.log | tail -80

if has export; then
    BEST=$("$PY" - "$R/sweep" <<'EOF'
import json, sys, pathlib
runs = [json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1], "runs").glob("*.json")]
runs = [r for r in runs if r["config"]["n_train"] == max(q["config"]["n_train"] for q in runs)]
best = min(runs, key=lambda r: r["best_val_err_px"])
print(best["config"]["name"])
EOF
)
    step "export: $BEST"
    CUDA_VISIBLE_DEVICES= "$PY" -m integrations.drone_mujoco.perception.export_onnx \
        --checkpoint "$R/sweep/checkpoints/$BEST.pt" --data "$DATA" --out "$R/onnx" > "$R/export.log" 2>&1 || rc=1
    tail -30 "$R/export.log"
fi

[[ -n ${SMI:-} ]] && kill "$SMI" 2> /dev/null
step "done rc $rc, wall $(( $(date +%s) - T0 )) s"
if [[ -s $R/gpu_util.csv ]]; then
    awk -F', ' '{u[$2]+=$3; n[$2]++} END {for (g in u) printf "[drone_perception] GPU %s mean utilization %.1f %% over %d samples\n", g, u[g]/n[g], n[g]}' "$R/gpu_util.csv"
fi
exit $rc
