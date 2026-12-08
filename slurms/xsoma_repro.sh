#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# imv-gpu: default  # one node; with 4 GPUs the job repeats the published 4-GPU layout
#SBATCH --job-name=xsoma_repro
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Repeat the published XSoma runs (third_party/xsoma, unchanged) on the GPUs of one node.
# Lesson and results: integrations/xsoma/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/xsoma_repro.sh
#   tools/submit.sh --export=ALL,ONE_MINUTES=6,AL_SEEDS="0" slurms/xsoma_repro.sh     # a shorter run
#   tools/submit.sh --export=ALL,EVAL_ONLY=<run folder> slurms/xsoma_repro.sh         # only finish the evaluation
#
# Phases:
#   A  layout AL on all GPUs of the node (at most 4): GPU 0 collects, the others update the policy.
#   B  the 1-GPU default, one run for each GPU at the same time (the published 1-GPU runs shared a node too).
#   C  the upstream checks and speed tests: check_sim, check_heads, bench_sim, bench_imagination.
# After each training, a new process runs the upstream evaluation of every checkpoint (2048 robots, one 20 s episode).
# Upstream evaluates inside the training process. On GPUs with 40 GB that process ran out of memory after
# 9 checkpoints ("Warp CUDA error 2: out of memory"). A new process evaluated 43 checkpoints with no error.
#
# Variables:
#   AL_SEEDS      seeds of phase A. Default "0 1". Empty skips the phase. A node with 1 GPU skips it too.
#   AL_MINUTES    training minutes of each phase A run. Default 4.
#   ONE_SEEDS     seeds of phase B. Default "0 1 2 3". Empty skips the phase.
#   ONE_MINUTES   training minutes of each phase B run. Default 15, as published.
#   CKPT_MINUTES  least minutes between two checkpoints. Default 0.25, as in the published runs with 2 to 4 GPUs
#                 (the published 1-GPU runs: 0.217). Upstream writes a checkpoint only at a log line, each
#                 50 iterations. So a slower GPU gives a wider grid.
#   CHECKS        0 skips phase C. Default 1.
#   EVAL_ONLY     a run folder of an earlier job. The job then trains nothing: it evaluates each run of that folder
#                 that has fewer evaluation records than checkpoints. It keeps the old records as eval_incomplete.jsonl.
#   XS            data folder. Default $IMV_DATA/xsoma
#   PY            Python of the uv environment. Default $XS/venv/bin/python
#   RUN           output folder. Default $XS/runs/<job id>
# Outputs: $RUN/xsoma_<n>gpu/seed<s>/ and $RUN/xsoma/seed<s>/ (config.json, log.jsonl, eval.jsonl, ckpt/),
#          $RUN/logs/*.log, $RUN/job_<job id>.json, and integrations/xsoma/results/repro_gpu.json.
#
# Install the environment once, on a login node (it needs the network), from the repository root:
#   source tools/env.sh                    # pixi and IMV_DATA from your site file
#   D=$IMV_DATA/xsoma
#   export UV_CACHE_DIR=$D/uv_cache UV_PYTHON_INSTALL_DIR=$D/uv_python
#   pixi exec uv venv --python 3.11 $D/venv
#   pixi exec uv pip install --python $D/venv/bin/python -r third_party/xsoma/requirements.txt pytest
# The Warp wheel on PyPI needs an NVIDIA driver of version 580 or newer (upstream README, "How to run").

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"

AL_SEEDS=${AL_SEEDS-0 1}
AL_MINUTES=${AL_MINUTES:-4}
ONE_SEEDS=${ONE_SEEDS-0 1 2 3}
ONE_MINUTES=${ONE_MINUTES:-15}
CKPT_MINUTES=${CKPT_MINUTES:-0.25}
CHECKS=${CHECKS:-1}
EVAL_ONLY=${EVAL_ONLY:-}
XS=${XS:-$IMV_DATA/xsoma}
PY=${PY:-$XS/venv/bin/python}
UP=$REPO/third_party/xsoma
JOB=${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}
RUN=${RUN:-$XS/runs/$JOB}
if [[ -n $EVAL_ONLY ]]; then RUN=$EVAL_ONLY AL_SEEDS="" ONE_SEEDS="" CHECKS=0; fi

[[ -x $PY ]] || { echo "[xsoma_repro] $PY is missing. Run the install block in this file." >&2; exit 2; }
[[ -f $UP/train.py ]] || { echo "[xsoma_repro] $UP is empty. Run: git submodule update --init third_party/xsoma" >&2; exit 2; }
mkdir -p "$RUN/logs"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=$RUN/mpl

mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
NGPU=${#GPU_NAMES[@]}
MIN_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -n 1)
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)
# JAX takes 90 % of the GPU memory by default. MuJoCo Warp needs its own share, so a small GPU gives JAX less.
if ((MIN_MEM < 60000)); then export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6; fi
echo "[xsoma_repro] job $JOB, $NGPU GPU(s): ${GPU_NAMES[0]:-none}, $MIN_MEM MiB, driver $DRIVER"
echo "[xsoma_repro] upstream commit $(git -C "$UP" rev-parse --short HEAD), output $RUN"
((NGPU >= 1)) || { echo "[xsoma_repro] no GPU on this node" >&2; exit 3; }

T_START=$(date +%s)
declare -A CODE
EVALS=()

train() {  # train NAME GPUS CACHE [train.py flags]: one upstream training run with its own compile caches
  local name=$1 gpus=$2 cache=$3
  shift 3
  mkdir -p "$XS/jax_cache/$cache" "$XS/warp_cache/$cache"
  (cd "$UP" && CUDA_VISIBLE_DEVICES=$gpus WARP_CACHE_PATH=$XS/warp_cache/$cache \
     "$PY" train.py --jax_cache "$XS/jax_cache/$cache" --ckpt_minutes "$CKPT_MINUTES" --eval_n 0 "$@") > "$RUN/logs/$name.log" 2>&1
}

evaluate() {  # evaluate NAME GPU RUN_DIR: the upstream evaluation of each checkpoint of one run, in a new process
  local name=$1 gpu=$2 dir=$3
  mkdir -p "$XS/warp_cache/eval$gpu"
  if [[ -s $dir/eval.jsonl ]]; then mv "$dir/eval.jsonl" "$dir/eval_incomplete.jsonl"; fi
  (cd "$UP" && CUDA_VISIBLE_DEVICES=$gpu WARP_CACHE_PATH=$XS/warp_cache/eval$gpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
     "$PY" -m xsoma.evaluate "$dir") > "$RUN/logs/eval_$name.log" 2>&1
}

evaluate_all() {  # evaluate_all NAME:DIR ...: one evaluation for each GPU at the same time
  local jobs=("$@") i g p
  for ((i = 0; i < ${#jobs[@]}; i += NGPU)); do
    local pids=()
    for ((g = 0; g < NGPU && i + g < ${#jobs[@]}; g++)); do
      p=${jobs[i + g]}
      evaluate "${p%%:*}" "$g" "${p#*:}" &
      pids+=("$!:${p%%:*}")
    done
    for p in "${pids[@]}"; do
      wait "${p%%:*}"
      CODE[eval_${p##*:}]=$?
      echo "[xsoma_repro] evaluation ${p##*:}: exit ${CODE[eval_${p##*:}]}, $(grep -c "^\[eval\]" "$RUN/logs/eval_${p##*:}.log") checkpoints"
    done
  done
}

# ---------------------------------------------------------------- phase A: layout AL on all GPUs (at most 4)
AL_GPUS=$((NGPU < 4 ? NGPU : 4))
if [[ -n $AL_SEEDS ]] && ((AL_GPUS >= 2)); then
  ids=$(seq -s, 0 $((AL_GPUS - 1)))
  for s in $AL_SEEDS; do
    t0=$(date +%s)
    train "al${AL_GPUS}_seed$s" "$ids" al --layout AL --minutes "$AL_MINUTES" --seed "$s" \
      --log_dir "$RUN/xsoma_${AL_GPUS}gpu/seed$s"
    CODE[al${AL_GPUS}_seed$s]=$?
    echo "[xsoma_repro] phase A seed $s: exit ${CODE[al${AL_GPUS}_seed$s]}, $(($(date +%s) - t0)) s"
    grep -E "^done:" "$RUN/logs/al${AL_GPUS}_seed$s.log" | tail -n 1
    EVALS+=("al${AL_GPUS}_seed$s:$RUN/xsoma_${AL_GPUS}gpu/seed$s")
  done
fi

# ---------------------------------------------------------------- phase B: the 1-GPU default, one run for each GPU
if [[ -n $ONE_SEEDS ]]; then
  read -r -a seeds <<< "$ONE_SEEDS"
  for ((i = 0; i < ${#seeds[@]}; i += NGPU)); do
    t0=$(date +%s)
    pids=()
    for ((g = 0; g < NGPU && i + g < ${#seeds[@]}; g++)); do
      s=${seeds[i + g]}
      train "one_seed$s" "$g" "one$g" --minutes "$ONE_MINUTES" --seed "$s" --log_dir "$RUN/xsoma/seed$s" &
      pids+=("$!:$s")
    done
    for p in "${pids[@]}"; do
      wait "${p%%:*}"
      CODE[one_seed${p##*:}]=$?
      echo "[xsoma_repro] phase B seed ${p##*:}: exit ${CODE[one_seed${p##*:}]}, $(($(date +%s) - t0)) s"
      grep -E "^done:" "$RUN/logs/one_seed${p##*:}.log" | tail -n 1
      EVALS+=("one_seed${p##*:}:$RUN/xsoma/seed${p##*:}")
    done
  done
fi

# ---------------------------------------------------------------- evaluation of each checkpoint, in new processes
if [[ -n $EVAL_ONLY ]]; then
  for dir in "$RUN"/xsoma*/seed*/; do
    dir=${dir%/}
    have=$(cat "$dir/eval.jsonl" 2>/dev/null | wc -l)
    want=$(find "$dir/ckpt" -name "*.npz" | wc -l)
    name=$(basename "$(dirname "$dir")")_$(basename "$dir")
    if ((have < want)); then EVALS+=("$name:$dir"); else echo "[xsoma_repro] $name: $have of $want records, complete"; fi
  done
fi
t0=$(date +%s)
((${#EVALS[@]} == 0)) || evaluate_all "${EVALS[@]}"
echo "[xsoma_repro] evaluation of ${#EVALS[@]} run(s): $(($(date +%s) - t0)) s"

# ---------------------------------------------------------------- phase C: upstream checks and speed tests
if [[ $CHECKS == 1 ]]; then
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  export WARP_CACHE_PATH=$XS/warp_cache/checks
  mkdir -p "$WARP_CACHE_PATH"
  for tool in bench_sim "bench_imagination n=4096" check_heads check_sim; do
    name=${tool%% *}
    t0=$(date +%s)
    # shellcheck disable=SC2086
    (cd "$UP" && CUDA_VISIBLE_DEVICES=0 "$PY" tools/$name.py ${tool#"$name"}) > "$RUN/logs/$name.log" 2>&1
    CODE[$name]=$?
    echo "[xsoma_repro] phase C $name: exit ${CODE[$name]}, $(($(date +%s) - t0)) s"
    tail -n 4 "$RUN/logs/$name.log"
  done
fi

# ---------------------------------------------------------------- record of the job
HOST=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk '{print $2}')
{
  echo "{"
  echo "  \"job\": \"$JOB\","
  echo "  \"host\": \"${HOST:-node-unknown}\","
  echo "  \"gpu\": \"${GPU_NAMES[0]}\","
  echo "  \"gpus\": $NGPU,"
  echo "  \"gpu_memory_mib\": $MIN_MEM,"
  echo "  \"driver\": \"$DRIVER\","
  echo "  \"jax_memory_fraction\": \"${XLA_PYTHON_CLIENT_MEM_FRACTION:-default}\","
  echo "  \"eval_only\": \"${EVAL_ONLY:+yes}\","
  echo "  \"upstream_commit\": \"$(git -C "$UP" rev-parse HEAD)\","
  echo "  \"al_seeds\": \"$AL_SEEDS\", \"al_minutes\": $AL_MINUTES, \"al_gpus\": $AL_GPUS,"
  echo "  \"one_seeds\": \"$ONE_SEEDS\", \"one_minutes\": $ONE_MINUTES, \"ckpt_minutes\": $CKPT_MINUTES,"
  echo "  \"seconds\": $(($(date +%s) - T_START)),"
  echo "  \"exit_codes\": {"
  first=1
  for k in "${!CODE[@]}"; do
    ((first)) || echo ","
    first=0
    printf '    "%s": %s' "$k" "${CODE[$k]}"
  done
  echo
  echo "  }"
  echo "}"
} > "$RUN/job_$JOB.json"
cat "$RUN/job_$JOB.json"

# The lesson reads the run folder and writes one results file with every number of its tables.
if [[ -f $REPO/integrations/xsoma/repro.py ]]; then
  pixi run --frozen -e pora python -m integrations.xsoma.repro collect "$RUN" || echo "[xsoma_repro] collect failed" >&2
fi
echo "[xsoma_repro] done in $(($(date +%s) - T_START)) s"
