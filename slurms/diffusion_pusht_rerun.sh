#!/bin/bash
#SBATCH --time=0-10:00:00
#SBATCH --nodes=1
# imv-gpu: default  # a node with 4 GPUs of compute capability 7.0 or higher (torch 2.3.1 with CUDA 12.1 wheels)
#SBATCH --job-name=diffusion_pusht_rerun
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Diffusion policy on PushT with the LeRobot fork that logs training to Rerun (third_party/lerobot-rerun-train-viz,
# unchanged). Lesson and results: imitation_learning/diffusion_pusht_rerun/README.md. Submit from the repository root:
#
#   tools/submit.sh --export=ALL,SMOKE=1 slurms/diffusion_pusht_rerun.sh    # test first: 60 steps, 4 episodes
#   tools/submit.sh slurms/diffusion_pusht_rerun.sh                         # the README run: 20,000 steps
#   tools/submit.sh --export=ALL,STAGES="eval report",RUN=DIR slurms/diffusion_pusht_rerun.sh   # some stages again
#
# Stages (all by default, in this order):
#   check   GPU, the two manifests, the digest of the exported fork, the tests of the lesson.
#   train   all 4 GPUs at the same time:
#           GPU 0     the training command of the fork's README with seed 100000, deterministic kernels, train.rrd;
#           GPU 1-3   the same command with the training seeds 100001, 100002 and 100003 (pins.EXTRA_SEEDS);
#           GPU 1     the repeat check: the first 400 steps again (SMOKE: 40), to test that the run repeats bit for bit;
#           GPU 1-3   the fork's eval.py on the reference lerobot/diffusion_pusht (branch v1.1), in shards.
#   eval    the fork's eval.py on our 4 last checkpoints, in shards over the 4 GPUs (eval_shards.py): the same
#           500 seeds 100000 to 100499 (SMOKE: 4), 10 shards of 50 episodes for each checkpoint, merged after.
#   report  summary.json, figures and one video (report.py). The full run writes into the lesson folder results/.
# The job samples nvidia-smi every 30 s into gpu_util.csv.
#
# Install once, on a machine with internet, from the repository root:
#   bash imitation_learning/diffusion_pusht_rerun/install_env.sh
#   source tools/env.sh; DPR=$IMV_DATA/diffusion_pusht_rerun
#   PYTHONPATH=$DPR/src HF_HOME=$DPR/hf_home $DPR/venv/bin/python imitation_learning/diffusion_pusht_rerun/fetch.py
#
# Variables:
#   SMOKE    1: the short test. Default 0.
#   STAGES   names of the stages. Default: all.
#   DPR      data folder. Default $IMV_DATA/diffusion_pusht_rerun
#   RUN      output folder. Default $DPR/runs/<job id> (SMOKE: $DPR/runs/smoke_<job id>)
#   RESULTS  folder for the report. Default: the lesson folder results/ (SMOKE: $RUN/report)

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"

LESSON=$REPO/imitation_learning/diffusion_pusht_rerun
DPR=${DPR:-$IMV_DATA/diffusion_pusht_rerun}
SMOKE=${SMOKE:-0}
MODE=full
[[ $SMOKE == 1 ]] && MODE=smoke
JOB=${SLURM_JOB_ID:-local}
if [[ $MODE == smoke ]]; then RUN=${RUN:-$DPR/runs/smoke_$JOB}; else RUN=${RUN:-$DPR/runs/$JOB}; fi
if [[ $MODE == smoke ]]; then RESULTS=${RESULTS:-$RUN/report}; else RESULTS=${RESULTS:-$LESSON/results}; fi
STAGES=${STAGES:-check train eval report}
PY=$DPR/venv/bin/python
mkdir -p "$RUN" || exit 1

# Offline: every input comes from fetch.py. DATA_DIR makes the fork read the data set from $DPR/data.
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$DPR/src
export HF_HOME=$DPR/hf_home HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export DATA_DIR=$DPR/data
export WANDB_MODE=offline WANDB_SILENT=true WANDB_CACHE_DIR=$RUN/wandb_home WANDB_CONFIG_DIR=$RUN/wandb_home \
    WANDB_DATA_DIR=$RUN/wandb_home
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

stage_line() {  # stage_line NAME CODE SECONDS: one line of stages.tsv (name, exit code, seconds, end time)
    printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(date +%s)" >> "$RUN/stages.tsv"
    echo "== $(date +%H:%M:%S) stage $1: exit $2 after $3 s"
}
want() { [[ " $STAGES " == *" $1 "* ]]; }
fail=0

echo "== job $JOB mode $MODE run $RUN stages: $STAGES"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN/gpu.txt"
lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1 > "$RUN/cpu.txt"
nproc >> "$RUN/cpu.txt"
# Utilization of each GPU every 30 s, for the whole job (report.py gives the mean for each GPU).
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 \
    >> "$RUN/gpu_util.csv" 2> /dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2> /dev/null' EXIT

if want check; then
    start=$(date +%s)
    code=0
    for f in "$DPR/ENV_MANIFEST.json" "$DPR/FETCH_MANIFEST.json" "$PY"; do
        [[ -e $f ]] || { echo "missing $f: run install_env.sh and fetch.py first" >&2; code=1; }
    done
    if ((code == 0)); then
        "$PY" -c "
import json, sys
sys.path.insert(0, '$LESSON')
import pins
got = pins.tree_digest('$DPR/src/lerobot')
assert got == pins.FORK_LEROBOT_TREE_SHA256, got
fetched = json.load(open('$DPR/FETCH_MANIFEST.json'))
assert fetched['dataset']['revision'] == pins.DATASET['revision']
assert fetched['reference']['revision'] == pins.REFERENCE['revision']
print('exported fork and fetched files match pins.py')
" || code=1
        "$PY" -m pytest -q -p no:cacheprovider "$LESSON/tests" || code=1
    fi
    stage_line check $code $(($(date +%s) - start))
    ((code == 0)) || exit 1
fi

# The node has 4 GPUs and the fork trains on one GPU only (no multi-GPU mode in train.py of July 2024).
# Thus the train stage runs the main run on GPU 0 and, at the same time, on GPUs 1 to 3: one run for each extra
# training seed, the repeat check (on GPU 1) and the evaluation of the reference policy, which does not depend on
# our training. The eval stage shards the 500 episodes of each of our checkpoints over all 4 GPUs.
NGPU=$(nvidia-smi -L | wc -l)   # 4 on the GPU nodes; with fewer GPUs, GPU i of this script is GPU i mod NGPU
g() { echo $(($1 % NGPU)); }
GPUS_ALL=$(seq -s, 0 $((NGPU - 1)))
GPUS_FREE=$( ((NGPU > 1)) && seq -s, 1 $((NGPU - 1)) || echo 0)
PER_GPU=6            # evaluation processes on one GPU (3.4 GB each at 50 environments)
PER_GPU_TRAINING=3   # evaluation processes on a GPU that also trains
SMOKE_ARG=$([[ $MODE == smoke ]] && echo smoke)
SMOKE_FLAG=$([[ $MODE == smoke ]] && echo --smoke)
REFERENCE=$HF_HOME/hub/$("$PY" "$LESSON/pins.py" reference)
read -r -a EXTRA < <("$PY" "$LESSON/pins.py" seeds)

run_train() {  # run_train GPU NAME FOLDER LOGPREFIX OVERRIDES...: one training run of the fork on one GPU
    local gpu=$1 name=$2 folder=$3 prefix=$4
    shift 4
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$LESSON/run_upstream.py" train --rrd "$prefix.rrd" --log "${prefix}_log.jsonl" \
        --deterministic -- "hydra.run.dir=$folder" "$@" > "$prefix.out" 2>&1
}

if want train; then
    start=$(date +%s)
    pids=()
    timed() {  # timed NAME COMMAND...: run, then write the stage line with the time of this part alone
        local name=$1
        shift
        "$@"
        local c=$?
        stage_line "$name" $c $(($(date +%s) - start))
        return $c
    }
    mapfile -t OVR < <("$PY" "$LESSON/pins.py" train $SMOKE_ARG)
    timed train run_train "$(g 0)" main "$RUN/train" "$RUN/train" "${OVR[@]}" &
    pids+=($!)
    gpu=1
    for seed in "${EXTRA[@]}"; do
        mkdir -p "$RUN/seeds/$seed"
        mapfile -t OVR < <("$PY" "$LESSON/pins.py" seed "$seed" $SMOKE_ARG)
        timed "train_seed$seed" run_train "$(g $gpu)" "seed$seed" "$RUN/seeds/$seed/train" "$RUN/seeds/$seed/train" \
            "${OVR[@]}" &
        pids+=($!)
        gpu=$((gpu % 3 + 1))
    done
    rm -rf "$RUN/repeat"
    mapfile -t OVR < <("$PY" "$LESSON/pins.py" repeat $SMOKE_ARG)
    timed repeat run_train "$(g 1)" repeat "$RUN/repeat" "$RUN/repeat" "${OVR[@]}" &
    pids+=($!)
    rm -rf "$RUN/eval_reference"
    timed eval_reference "$PY" "$LESSON/eval_shards.py" --run "$RUN" --policy "reference=$REFERENCE" --gpus "$GPUS_FREE" \
        --per-gpu $PER_GPU_TRAINING $SMOKE_FLAG > "$RUN/eval_reference.out" 2>&1 &
    pids+=($!)
    for pid in "${pids[@]}"; do
        wait "$pid" || fail=1
    done
    grep -v "it/s\]" "$RUN/train.out" | tail -3
    tail -2 "$RUN/eval_reference.out"
fi

if want eval; then
    start=$(date +%s)
    POLICIES=(--policy "ours=$RUN/train/checkpoints/last/pretrained_model")
    for seed in "${EXTRA[@]}"; do
        [[ -d $RUN/seeds/$seed/train/checkpoints/last ]] && \
            POLICIES+=(--policy "seed$seed=$RUN/seeds/$seed/train/checkpoints/last/pretrained_model")
    done
    [[ -f $RUN/eval_reference/eval_info.json ]] || POLICIES+=(--policy "reference=$REFERENCE")
    for item in "${POLICIES[@]}"; do [[ $item == *=* ]] && rm -rf "$RUN/eval_${item%%=*}"; done
    "$PY" "$LESSON/eval_shards.py" --run "$RUN" "${POLICIES[@]}" --gpus "$GPUS_ALL" --per-gpu $PER_GPU $SMOKE_FLAG \
        > "$RUN/eval.out" 2>&1
    code=$?
    grep "episodes in" "$RUN/eval.out"
    stage_line eval $code $(($(date +%s) - start))
    ((code == 0)) || fail=1
fi

if want report; then
    start=$(date +%s)
    "$PY" "$LESSON/report.py" --run "$RUN" --out "$RESULTS" --mode "$MODE" --job "$JOB"
    code=$?
    stage_line report $code $(($(date +%s) - start))
    ((code == 0)) || fail=1
fi
du -sh "$RUN"/*.rrd "$RUN"/seeds/*/*.rrd 2> /dev/null
exit $fail
