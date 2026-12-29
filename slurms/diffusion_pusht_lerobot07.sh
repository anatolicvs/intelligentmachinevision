#!/bin/bash
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
# GPU: a node with GPUs of compute capability 7.5 or higher (torch 2.15.0 with CUDA 13.2 wheels)
#SBATCH --job-name=diffusion_pusht_lerobot07
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --exclusive
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The diffusion policy of the fork part of imitation_learning/diffusion_pusht_rerun, trained and evaluated again
# with LeRobot 0.7.0 (lerobot-train, lerobot-eval). Lesson: imitation_learning/diffusion_pusht_rerun/lerobot07/README.md.
# Submit from the repository root:
#
#   sbatch --test-only slurms/diffusion_pusht_lerobot07.sh                  # check the request, no job
#   sbatch --time=01:30:00 --export=ALL,SMOKE=1 slurms/diffusion_pusht_lerobot07.sh   # pilot: 1,000 steps
#   sbatch slurms/diffusion_pusht_lerobot07.sh                              # the README run
#   sbatch --export=ALL,STAGES="eval report",RUN=DIR slurms/diffusion_pusht_lerobot07.sh   # stages again
#
# Stages (all by default, in this order):
#   check   GPUs, the two manifests, the data set hashes against pins07.py, the tests of lerobot07/.
#   train   pool07.py: NSEEDS training runs, seeds 100000 to 100000 + NSEEDS - 1. LAYOUT gives the number of runs
#           on each GPU at the same time; a new run starts when one ends. Each run: run07.py -> lerobot-train
#           with the recipe flags of pins07.py, 20,000 steps (SMOKE: 1,000), evaluation during training every
#           1,500 steps on 50 episodes (SMOKE: every 500 steps). By default run07.py skips optimizer_state.safetensors
#           (2.10 GB per run), keeping peak checkpoint disk use at ~1.05 GB per seed.
#   eval    eval07.py: lerobot-eval of the last checkpoint of each run and of the published lerobot/diffusion_pusht
#           (branch main), in shards over all GPUs: the 500 seeds 100000 to 100499 (SMOKE: 100000 to 100099),
#           shards of EVAL_SHARD episodes run as one batch of environments, EVAL_PER_GPU shards on one GPU at once.
#   report  results JSON, figures (report07.py). The full run writes into lerobot07/results/.
# The job samples nvidia-smi (utilization, memory used and total) into gpu_util.csv and the CPU load
# (/proc/loadavg, busy share of all cores from /proc/stat) into cpu_load.csv, every LOG_S seconds.
#
# Install once, on a machine with internet, from the repository root:
#   bash imitation_learning/diffusion_pusht_rerun/lerobot07/install_env.sh
#   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}; L07=$IMV_DATA/diffusion_pusht_rerun/lerobot07
#   HF_HOME=$L07/hf_home $L07/venv/bin/python imitation_learning/diffusion_pusht_rerun/lerobot07/fetch07.py --legacy-probe
#
# Variables:
#   SMOKE                1: the pilot. Default 0.
#   STAGES               names of the stages. Default: check train eval report.
#   L07                  data folder. Default $IMV_DATA/diffusion_pusht_rerun/lerobot07.
#   RUN                  output folder. Default $L07/runs/<job id> (SMOKE: $L07/runs/smoke_<job id>).
#   RESULTS              folder of the report. Default lerobot07/results/ of the lesson (SMOKE: $RUN/report).
#   LAYOUT               training runs on each GPU at the same time, one number for each GPU. Default: as many runs as
#                        fit into VRAM_SHARE of the memory of each GPU at RUN_MIB each. With 0.90 and 6,200 MiB: 20 runs
#                        on an H200 NVL (141 GB), 13 on an H100 NVL (94 GB), 11 on an A100 80 GB, 6 on an L40S (48 GB).
#   VRAM_SHARE           share of the GPU memory for the training runs. Default 0.90.
#   RUN_MIB              GPU memory of one training run in MiB. Default 6200 (nvidia-smi: 6,147 MiB a run).
#   TRAIN_STEPS          steps of each training run, for example 200000. Default: the 20,000 steps of the lesson.
#   MPS                  1 (default): the training runs of one GPU compute at the same time (NVIDIA Multi-Process Service).
#                        0: they take turns. Measured in lerobot07/README.md, section "Several runs on one GPU".
#   NSEEDS               number of training runs. Default: the sum of LAYOUT, so that all runs start at once.
#   WORKERS              DataLoader processes of each training run (--num_workers). Default: cores / active runs - 2,
#                        at least 1, at most 12.
#   EVAL_PER_GPU         lerobot-eval processes on one GPU at the same time. Default: as many as fit into VRAM_SHARE
#                        of the smallest GPU memory at EVAL_MIB each, at most cores / (GPUs * OMP_NUM_THREADS).
#   EVAL_MIB             GPU memory of one lerobot-eval process at EVAL_SHARD 100, in MiB. Default 2400 (nvidia-smi:
#                        12 processes on one GPU held 24,530 MiB; 2400 adds cuDNN workspace headroom).
#   EVAL_SHARD           episodes of one evaluation shard, run as one batch of environments. Default 100.
#   KEEP_OPTIMIZER_STATE 1: write optimizer_state.safetensors (2.10 GB per run). Default 0.
#   PRUNE_CHECKPOINTS    checkpoint cleanup after eval exits 0: none, keep_first, all. Default keep_first (SMOKE: all).
#   LOG_S                seconds between two samples of nvidia-smi and of the CPU load. Default 30 (SMOKE: 5).
#   OMP_NUM_THREADS      threads of each process. Default 2.
#   TENSORBOARD_ROOT     event files of the training runs go to $TENSORBOARD_ROOT/diffusion_pusht_rerun/. Default
#                        $IMV_DATA/tensorboard. View: tensorboard --logdir "$TENSORBOARD_ROOT/diffusion_pusht_rerun"

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}

PART=$REPO/imitation_learning/diffusion_pusht_rerun/lerobot07
L07=${L07:-$IMV_DATA/diffusion_pusht_rerun/lerobot07}
SMOKE=${SMOKE:-0}
MODE=full
[[ $SMOKE == 1 ]] && MODE=smoke
JOB=${SLURM_JOB_ID:-local}
if [[ $MODE == smoke ]]; then RUN=${RUN:-$L07/runs/smoke_$JOB}; else RUN=${RUN:-$L07/runs/$JOB}; fi
if [[ $MODE == smoke ]]; then RESULTS=${RESULTS:-$RUN/report}; else RESULTS=${RESULTS:-$PART/results}; fi
STAGES=${STAGES:-check train eval report}
VRAM_SHARE=${VRAM_SHARE:-0.90}
RUN_MIB=${RUN_MIB:-6200}
LAYOUT=${LAYOUT:-$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits |
    awk -v s="$VRAM_SHARE" -v r="$RUN_MIB" '{n = int($1 * s / r); if (n < 1) n = 1; printf "%s%d", (NR > 1 ? " " : ""), n}')}
AT_ONCE=0
for k in $LAYOUT; do AT_ONCE=$((AT_ONCE + k)); done
NSEEDS=${NSEEDS:-$AT_ONCE}
NCPU=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
ACTIVE=$((NSEEDS < AT_ONCE ? NSEEDS : AT_ONCE))
W=$((NCPU / ACTIVE - 2))
WORKERS=${WORKERS:-$((W < 1 ? 1 : W > 12 ? 12 : W))}
OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
EVAL_SHARD=${EVAL_SHARD:-100}
EVAL_MIB=${EVAL_MIB:-2400}
NGPU=$(nvidia-smi -L | wc -l)
GPUS_ALL=$(seq -s, 0 $((NGPU - 1)))
E=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1 |
    awk -v s="$VRAM_SHARE" -v r="$EVAL_MIB" '{n = int($1 * s / r); print (n < 1 ? 1 : n)}')
C=$((NCPU / (NGPU * OMP_NUM_THREADS)))
((C < 1)) && C=1
EVAL_PER_GPU=${EVAL_PER_GPU:-$((E < C ? E : C))}
KEEP_OPTIMIZER_STATE=${KEEP_OPTIMIZER_STATE:-0}
if [[ $MODE == smoke ]]; then PRUNE_CHECKPOINTS=${PRUNE_CHECKPOINTS:-all}; else PRUNE_CHECKPOINTS=${PRUNE_CHECKPOINTS:-keep_first}; fi
if [[ $MODE == smoke ]]; then LOG_S=${LOG_S:-5}; else LOG_S=${LOG_S:-30}; fi
PY=$L07/venv/bin/python
SMOKE_FLAG=$([[ $MODE == smoke ]] && echo --smoke)
OPT_FLAG=$([[ $KEEP_OPTIMIZER_STATE == 1 ]] && echo --keep-optimizer-state)
mkdir -p "$RUN" || exit 1

# Keep all bulk caches in $L07 ($IMV_DATA) and ephemeral temp files on node-local storage so --export=ALL
# never inherits a network-home TMPDIR or writes caches under $HOME.
OWN_TMP=""
if [[ -n ${SLURM_TMPDIR:-} && -d ${SLURM_TMPDIR:-} ]]; then
    JOB_TMP=$SLURM_TMPDIR
else
    JOB_TMP=/tmp/imv_l07_${JOB}_$$
    OWN_TMP=$JOB_TMP
    mkdir -p "$JOB_TMP" || exit 1
fi
mkdir -p "$L07/cache/torch" "$L07/cache/xdg" "$JOB_TMP/config" "$JOB_TMP/data" "$JOB_TMP/state" \
    "$JOB_TMP/mpl" "$JOB_TMP/triton" || exit 1
export TMPDIR=$JOB_TMP TEMP=$JOB_TMP TMP=$JOB_TMP

# Offline: every input comes from fetch07.py. The data set is a plain folder ($L07/data/pusht, --dataset.root).
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 LEROBOT07_ROOT=$L07
export HF_HOME=$L07/hf_home HF_HUB_CACHE=$L07/hf_home/hub HF_DATASETS_CACHE=$L07/hf_home/datasets \
    HF_LEROBOT_HOME=$L07/hf_home/lerobot HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME=$L07/cache/torch XDG_CACHE_HOME=$L07/cache/xdg
export XDG_CONFIG_HOME=$JOB_TMP/config XDG_DATA_HOME=$JOB_TMP/data XDG_STATE_HOME=$JOB_TMP/state
export MPLCONFIGDIR=$JOB_TMP/mpl TRITON_CACHE_DIR=$JOB_TMP/triton
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS

stage_line() {  # stage_line NAME CODE SECONDS: one line of stages.tsv (name, exit code, seconds, end time)
    printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(date +%s)" >> "$RUN/stages.tsv"
    echo "== $(date +%H:%M:%S) stage $1: exit $2 after $3 s"
}
want() { [[ " $STAGES " == *" $1 "* ]]; }
cpu_sampler() {  # epoch, load average of 1 minute, busy share of all cores (%) since the last sample
    local prev cur busy total
    read -r -a prev < <(head -1 /proc/stat)
    while sleep "$LOG_S"; do
        read -r -a cur < <(head -1 /proc/stat)
        busy=0
        total=0
        for i in 1 2 3 4 5 6 7 8; do total=$((total + cur[i] - prev[i])); done
        busy=$((total - (cur[4] - prev[4]) - (cur[5] - prev[5])))
        echo "$(date +%s),$(cut -d' ' -f1 /proc/loadavg),$((total > 0 ? 100 * busy / total : 0))" >> "$RUN/cpu_load.csv"
        prev=("${cur[@]}")
    done
}
fail=0

echo "== job $JOB mode $MODE run $RUN stages: $STAGES seeds: $NSEEDS layout: $LAYOUT workers: $WORKERS" \
    "eval per GPU: $EVAL_PER_GPU shard: $EVAL_SHARD prune: $PRUNE_CHECKPOINTS tmp: $JOB_TMP"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$RUN/gpu.txt"
lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1 > "$RUN/cpu.txt"
echo "$NCPU" >> "$RUN/cpu.txt"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits \
    -l "$LOG_S" >> "$RUN/gpu_util.csv" 2> /dev/null &
GPU_SAMPLER=$!
cpu_sampler &
CPU_SAMPLER=$!
trap 'kill $GPU_SAMPLER $CPU_SAMPLER 2> /dev/null; [[ -n $OWN_TMP ]] && rm -rf "$OWN_TMP"' EXIT

PUBLISHED=$("$PY" "$PART/pins07.py" published)
read -r -a SEEDS < <("$PY" "$PART/pins07.py" seeds "$NSEEDS")

if want check; then
    start=$(date +%s)
    code=0
    for f in "$L07/ENV_MANIFEST.json" "$L07/FETCH_MANIFEST.json" "$PY" "$PUBLISHED/model.safetensors"; do
        [[ -e $f ]] || { echo "missing $f: run install_env.sh and fetch07.py first" >&2; code=1; }
    done
    if ((code == 0)); then
        "$PY" -c "
import hashlib, json, pathlib, sys
sys.path.insert(0, '$PART')
import pins07
fetched = json.load(open('$L07/FETCH_MANIFEST.json'))
assert fetched['dataset']['revision'] == pins07.DATASET['revision']
assert fetched['published']['revision'] == pins07.PUBLISHED['revision']
for name, want in pins07.DATASET['files'].items():
    got = hashlib.sha256(pathlib.Path('$L07/data/pusht', name).read_bytes()).hexdigest()
    assert got == want, (name, got)
print('data set files and manifests match pins07.py')
" || code=1
        CUDA_VISIBLE_DEVICES= "$PY" -m pytest -q -p no:cacheprovider "$PART/tests" || code=1
    fi
    stage_line check $code $(($(date +%s) - start))
    ((code == 0)) || exit 1
fi

if want train; then
    start=$(date +%s)
    rm -rf "$RUN/seeds"
    if [[ ${MPS:-1} == 1 ]]; then
        export CUDA_MPS_PIPE_DIRECTORY=$JOB_TMP/mps CUDA_MPS_LOG_DIRECTORY=$RUN/mps
        mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
        nvidia-cuda-mps-control -d || exit 1
    fi
    "$PY" "$PART/pool07.py" train --run "$RUN" --seeds "$NSEEDS" --layout "$LAYOUT" --ngpu "$NGPU" \
        --workers "$WORKERS" $SMOKE_FLAG $OPT_FLAG \
        > "$RUN/train.out" 2>&1
    code=$?
    [[ ${MPS:-1} == 1 ]] && echo quit | nvidia-cuda-mps-control
    grep "exit" "$RUN/train.out"
    # Remove any small training_state metadata left behind (evaluation uses pretrained_model only).
    rm -rf "$RUN"/seeds/*/train/checkpoints/*/training_state
    stage_line train $code $(($(date +%s) - start))
    ((code == 0)) || fail=1
fi

if want eval; then
    start=$(date +%s)
    POLICIES=()
    for seed in "${SEEDS[@]}"; do
        ckpt=$RUN/seeds/$seed/train/checkpoints/last/pretrained_model
        [[ -d $ckpt ]] && POLICIES+=(--policy "seed$seed=$ckpt") && rm -rf "$RUN/eval_seed$seed"
    done
    rm -rf "$RUN/eval_published"
    POLICIES+=(--policy "published=$PUBLISHED")
    "$PY" "$PART/eval07.py" --run "$RUN" "${POLICIES[@]}" --gpus "$GPUS_ALL" --per-gpu "$EVAL_PER_GPU" \
        --shard "$EVAL_SHARD" $SMOKE_FLAG \
        > "$RUN/eval.out" 2>&1
    code=$?
    grep "episodes in\|failed" "$RUN/eval.out"
    if ((code == 0)); then
        if [[ $PRUNE_CHECKPOINTS == all ]]; then
            rm -rf "$RUN"/seeds/*/train/checkpoints
        elif [[ $PRUNE_CHECKPOINTS == keep_first ]]; then
            for seed in "${SEEDS[@]:1}"; do
                rm -rf "$RUN/seeds/$seed/train/checkpoints"
            done
        fi
    fi
    stage_line eval $code $(($(date +%s) - start))
    ((code == 0)) || fail=1
fi

if want report; then
    start=$(date +%s)
    "$PY" "$PART/report07.py" --run "$RUN" --out "$RESULTS" --mode "$MODE" --job "$JOB"
    code=$?
    stage_line report $code $(($(date +%s) - start))
    ((code == 0)) || fail=1
fi
du -sh "$RUN" 2> /dev/null
exit $fail
