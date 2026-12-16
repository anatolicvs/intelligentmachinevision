#!/bin/bash
#SBATCH --time=0-05:00:00
#SBATCH --nodes=1
# imv-gpu: default  # one node; all runs share its GPUs through CUDA MPS
#SBATCH --job-name=rl_repeat_runs
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Does one seed give the same weights again? This job trains one configuration of two lessons two times each and
# compares the final weights and the success curves:
#   reinforcement_learning/offline_actor_critic (OAC) and reinforcement_learning/offline_to_online (O2O).
# From the repository root:
#
#   tools/submit.sh --test-only slurms/rl_repeat_runs.sh
#   tools/submit.sh slurms/rl_repeat_runs.sh
#
# Variables:
#   OAC_RUNS  runs ALGORITHM:TASK:ALPHA:SEED:MODE, MODE default or exact (exact: the option --deterministic).
#             Each run trains two times.
#   O2O_RUNS  runs NAME:SEED:MODE of the group s3_compare of the lesson (a configuration of the README, Part III).
#   STEPS     training steps of each OAC run. Default 1000000
#   OAC_ROOT, O2O   data folders of the lessons. Default $IMV_DATA/offline_actor_critic, $IMV_DATA/offline_to_online
#   OUT       results folder. Default $IMV_DATA/rl_repeat_runs/<job id>
# The runs write to /dev/shm. The job keeps only the CSV files, the logs and compare.json. A pair NAME__stored
# compares the first run with the run of the sweep that the lesson README reports.
# TensorBoard: $TENSORBOARD_ROOT/<lesson>/<run> (default $IMV_DATA/tensorboard).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
JOB=${SLURM_JOB_ID:-local}
OAC_ROOT=${OAC_ROOT:-$IMV_DATA/offline_actor_critic}
O2O=${O2O:-$IMV_DATA/offline_to_online}
OUT=${OUT:-$IMV_DATA/rl_repeat_runs/$JOB}
STEPS=${STEPS:-1000000}
OAC_RUNS=${OAC_RUNS-fql:cube:100:10:default fql:cube:100:10:exact fql:antsoccer:10:10:exact iql:cube:1:10:default sacbc:cube:300:10:default}
O2O_RUNS=${O2O_RUNS-cube-double_yours_utd2:2:default cube-double_yours_utd2:2:exact antsoccer_offline_a10_k1000000:2:exact}
WORK=/dev/shm/rl_repeat_$JOB
mkdir -p "$OUT" "$WORK/data" "$WORK/oac" "$WORK/o2o" || exit 1
cp -r "$REPO/reinforcement_learning/offline_actor_critic" "$WORK/oac_code" && \
cp -r "$REPO/reinforcement_learning/offline_to_online" "$WORK/o2o_code" || exit 1  # later edits do not change the job
cp "$O2O"/ogbench_data/*.npz "$WORK/data/" || exit 1

export OGBENCH_DATA_DIR=$WORK/data PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
export WANDB_MODE=disabled MUJOCO_GL=egl TQDM_MININTERVAL=60
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR=$WORK/inductor TRITON_CACHE_DIR=$WORK/triton
NGPU=$(nvidia-smi -L | wc -l)
{ echo "job $JOB, $NGPU GPUs"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1; } | tee "$OUT/node.txt"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 30 >"$OUT/gpu_util.csv" &
SMI=$!
export CUDA_MPS_PIPE_DIRECTORY=$WORK/mps CUDA_MPS_LOG_DIRECTORY=$WORK/mps_log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d || unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
keep() {  # the small files of each run
    (cd "$WORK" && find oac o2o -name '*.csv' -o -name 'digests.jsonl' -o -name 'flags.json' -o -name '*.log' |
        cpio -pdm --quiet "$OUT")
}
cleanup() {
    [[ -n ${CUDA_MPS_PIPE_DIRECTORY:-} ]] && echo quit | nvidia-cuda-mps-control
    kill "$SMI" 2>/dev/null
    keep
    rm -rf "$WORK"
}
trap cleanup EXIT

declare -A ENVS=([cube]=cube-single-play-singletask-task1-v0 [antsoccer]=antsoccer-arena-navigate-singletask-task1-v0)
PIDS=() N=0
start() {  # start NAME FOLDER COMMAND...: one background run on the next GPU
    local NAME=$1 DIR=$2 T0
    shift 2
    ( cd "$DIR" || exit 1
      T0=$(date +%s)
      CUDA_VISIBLE_DEVICES=$((N % NGPU)) "$@" >"$DIR/$NAME.log" 2>&1
      CODE=$?
      echo "{\"run\": \"$NAME\", \"exit\": $CODE, \"seconds\": $(($(date +%s) - T0))}" >>"$OUT/runs.jsonl"
      exit $CODE ) &
    PIDS+=($!)
    N=$((N + 1))
}

PAIRS=()
for R in $OAC_RUNS; do
    IFS=: read -r ALGO TASK ALPHA SEED MODE <<<"$R"
    NAME=${ALGO}_${TASK}_a${ALPHA}_sd${SEED}_$MODE
    FLAG=()
    [[ $MODE == exact ]] && FLAG=(--deterministic)
    for K in 1 2; do
        PYTHONPATH=$WORK/oac_code/src start "oac_${NAME}_$K" "$WORK/oac" \
            "$OAC_ROOT/venv/bin/python" "$WORK/oac_code/src/scripts/run.py" --which_gpu=0 --run_group=repeat \
            --base_config="$ALGO" --env_name="${ENVS[$TASK]}" --seed="$SEED" --alpha="$ALPHA.0" \
            --training_steps="$STEPS" --eval_interval=100000 --log_interval=10000 --num_eval_trajectories=50 \
            --exp_name="${NAME}_$K" "${FLAG[@]}"
    done
    PAIRS+=(--pair "oac_$NAME" "$WORK/oac/exp/repeat/${NAME}_1" "$WORK/oac/exp/repeat/${NAME}_2")
    PAIRS+=(--pair "oac_${NAME}__stored" "$WORK/oac/exp/repeat/${NAME}_1"
            "$OAC_ROOT/runs/main/exp/sweep/sd${SEED}_${ALGO}_${ENVS[$TASK]}_a$ALPHA.0")
done
for R in $O2O_RUNS; do
    IFS=: read -r NAME SEED MODE <<<"$R"
    EXACT=0
    [[ $MODE == exact ]] && EXACT=1
    ARGS=$("$O2O/venv/bin/python" - "$WORK/o2o_code" "$O2O/runs/main" "$NAME" "$SEED" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import experiments as e
spec = next(s for s in e.stage_wave3(sys.argv[2]) if s["run_group"] == "s3_compare"
            and s["exp_name"] == sys.argv[3] and s["seed"] == int(sys.argv[4]))
print(" ".join(e.to_argv({k: v for k, v in spec.items() if k != "run_group"}, e.FULL)))
PY
    ) || { echo "no run $R in s3_compare"; continue; }
    DIRS=()
    for K in 1 2; do
        # shellcheck disable=SC2086  # ARGS is a list of options
        PYTHONPATH=$WORK/o2o_code/src start "o2o_${NAME}_sd${SEED}_${MODE}_$K" "$WORK/o2o" \
            "$O2O/venv/bin/python" "$WORK/o2o_code/src/scripts/train_offline_online.py" $ARGS \
            --run_group=repeat --exp_name="${NAME}_$MODE$K" --deterministic=$EXACT --save_root="$WORK/o2o"
        DIRS+=("$WORK/o2o/repeat/${NAME}_$MODE${K}_sd${SEED}")
    done
    PAIRS+=(--pair "o2o_${NAME}_sd${SEED}_$MODE" "${DIRS[0]}" "${DIRS[1]}")
    STORED=$(ls -d "$O2O/runs/main/s3_compare/${NAME}_sd${SEED}"_* | head -1)
    PAIRS+=(--pair "o2o_${NAME}_sd${SEED}_${MODE}__stored" "${DIRS[0]}" "$STORED")
done
echo "[repeat] $N runs on $NGPU GPUs"
CODE=0
for P in "${PIDS[@]}"; do wait "$P" || CODE=1; done

# The folder names of the second lesson end with the options of the run: complete them now.
ARGS=()
for X in "${PAIRS[@]}"; do
    if [[ $X == "$WORK"/o2o/* ]]; then X=$(ls -d "$X"_* 2>/dev/null | head -1); fi
    ARGS+=("${X:-missing}")
done
"$O2O/venv/bin/python" "$REPO/reinforcement_learning/kaggle/compare_repeats.py" --out "$OUT/compare.json" "${ARGS[@]}" || CODE=1
cat "$OUT/runs.jsonl"
exit $CODE
