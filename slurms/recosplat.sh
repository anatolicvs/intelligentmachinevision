#!/bin/bash
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
# imv-gpu: default  # flash attention in bfloat16 needs an Ampere or newer GPU; the job uses all GPUs of the node
#SBATCH --job-name=recosplat
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The ReCoSplat lesson (perception/recosplat/README.md), all GPU stages. Submit from the repository root:
#
#   tools/submit.sh slurms/recosplat.sh                                           all stages on one node
#   tools/submit.sh --array=0-5 --export=ALL,STAGES="re10k" slurms/recosplat.sh   one stage on six nodes
#
# Install once, on a machine with internet:
#   bash perception/recosplat/install_env.sh
#   bash integrations/anysplat/install_env.sh        (only for the stage anysplat)
#
# Stages, in this order:
#   tests       pytest of perception/recosplat/tests with the released weights (GPU 0)
#   speed       views per second, memory and cache size against the stream length, alone on GPU 0
#   experiment  ReCoSplat on the MuJoCo streams, three input modes
#   anysplat    AnySplat on the same streams
#   probe       known pose errors in the posed mode, with and without the render-and-compare signal, on the MuJoCo
#               streams and on 64 real videos. Needs internet on the node (2.4 GB into LOCAL).
#   float32     the attention of a GPU below compute capability 8.0 (float32, as on a T4) against the released
#               bfloat16 flash kernel: the same rooms and textured orbits, 8 and 64 views, both kernels on this node.
#   re10k       the RealEstate10K rows of the paper with the upstream evaluation. Needs internet on the node: each
#               node fetches its part of the test chunks (56 GB in total) into LOCAL.
#
# Settings: STAGES, RUN (default the job id), SMOKE=1 (1 scene per stage, 1 chunk file of RealEstate10K),
# P (processes per GPU, 4), P_RE10K (processes per GPU of the stage re10k, 6), SCENES_DIR (80-view scenes, default
# $IMV_DATA/anysplat/scenes80), SEEDS (16), LONG_SEEDS (8), LOCAL (scratch folder on the node, default /dev/shm),
# PROTOCOLS ("re10k_64 re10k_128") and MODES ("posed_calibrated unposed_calibrated") of the stage re10k. A scene without
# poses takes about 30 times as long as a scene with poses, because the evaluation refines each target camera.
# With --array, each node takes its share of every stage except tests and speed.
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
ROOT=${RECOSPLAT_ROOT:-$IMV_DATA/recosplat}
ANY=${ANYSPLAT_ROOT:-$IMV_DATA/anysplat}
STAGES=${STAGES:-tests speed experiment anysplat probe float32 re10k}
RUN=${RUN:-${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}}
SMOKE=${SMOKE:-0}
R=$ROOT/runs/$RUN
NODE=${SLURM_ARRAY_TASK_ID:-0}
NODES=${SLURM_ARRAY_TASK_COUNT:-1}
NGPU=$(nvidia-smi -L | wc -l)
P=${P:-4}
P_RE10K=${P_RE10K:-6}
SEEDS=${SEEDS:-16}
LONG_SEEDS=${LONG_SEEDS:-8}
LOCAL=${LOCAL:-/dev/shm/recosplat_${USER}_${SLURM_JOB_ID:-local}}
SCN=${SCENES_DIR:-$ANY/scenes80}
mkdir -p "$R" "$LOCAL" || exit 1
PORA=$REPO/.pixi/envs/pora/bin/python
export RECOSPLAT_ROOT=$ROOT TORCH_HOME=$ROOT/torch_home MUJOCO_GL=egl PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYTHONPATH
CORES=$(env -u OMP_NUM_THREADS nproc)
echo "[recosplat] stages: $STAGES, node $NODE of $NODES, GPUs: $NGPU, cores: $CORES"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used --format=csv -l 15 > "$R/gpu_util_$NODE.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null; rm -rf "$LOCAL"' EXIT

# The job runs a copy of the lesson code, so an edit in the repository does not change a job in progress.
CODE=$R/code_$NODE
mkdir -p "$CODE/perception" "$CODE/integrations/anysplat"
cp -r perception/__init__.py perception/recosplat "$CODE/perception/" || exit 1
cp integrations/anysplat/*.py "$CODE/integrations/anysplat/" || exit 1
export ANYSPLAT_SRC=${ANYSPLAT_SRC:-$REPO/third_party/AnySplat}

reco() { "$ROOT/venv/bin/python" "$@"; }
any() { HF_HOME=$ANY/hf_home TORCH_HOME=$ANY/torch_home HF_HUB_OFFLINE=1 "$ANY/venv/bin/python" "$@"; }
has() { [[ " $STAGES " == *" $1 "* ]]; }

# fan NAME P CMD...: P copies of CMD on each GPU. @SHARD@ and @NUM@ in CMD become the process index and the count.
fan() {
  local name=$1 p=$2 t0=$SECONDS rc=0 pids=() g k
  shift 2
  local num=$((NODES * NGPU * p))
  for ((g = 0; g < NGPU; g++)); do
    for ((k = 0; k < p; k++)); do
      local s=$((NODE * NGPU * p + g * p + k)) cmd=("${@//@NUM@/$num}")
      CUDA_VISIBLE_DEVICES=$g "${cmd[@]//@SHARD@/$s}" > "$R/${name}_$s.log" 2>&1 &
      pids+=($!)
    done
  done
  for k in "${pids[@]}"; do wait "$k" || rc=$?; done
  echo "[recosplat] $name: $num processes on $NODES node(s), exit $rc after $((SECONDS - t0)) s"
}

LIMIT=()
if [[ $SMOKE == 1 ]]; then LIMIT=(--limit 1); P=1; P_RE10K=1; LONG_SEEDS=1; fi

if has speed || has experiment || has anysplat || has probe || has float32; then
  t0=$SECONDS
  if [[ ! -f $SCN/orbit_tex_s0.npz ]]; then
    "$PORA" -m integrations.anysplat.scenes --views 80 --coarse --plain --out "$SCN" --seeds $(seq 0 $((SEEDS - 1))) \
      --workers "$((CORES / 2))" > "$R/scenes_$NODE.log" 2>&1
  fi
  "$PORA" -m perception.recosplat.room --views 80 --out "$LOCAL/room" --seeds $(seq 0 $((SEEDS - 1))) \
    --workers "$((CORES / 4))" >> "$R/scenes_$NODE.log" 2>&1
  if has experiment || has anysplat; then
    "$PORA" -m integrations.anysplat.scenes --views 320 --out "$LOCAL/long" --seeds $(seq 0 $((LONG_SEEDS - 1))) \
      --workers "$((CORES / 2))" >> "$R/scenes_$NODE.log" 2>&1
    "$PORA" -m perception.recosplat.room --views 320 --out "$LOCAL/long" --seeds $(seq 0 $((LONG_SEEDS - 1))) \
      --workers "$((CORES / 4))" >> "$R/scenes_$NODE.log" 2>&1
  fi
  has speed && "$PORA" -m integrations.anysplat.scenes --views 750 --out "$LOCAL/speed" --seeds 0 --paths flythrough \
    --workers 1 >> "$R/scenes_$NODE.log" 2>&1
  echo "[recosplat] scenes after $((SECONDS - t0)) s"
fi

cd "$CODE" || exit 1
if has tests; then
  CUDA_VISIBLE_DEVICES=0 reco -m pytest -q perception/recosplat/tests > "$R/tests.log" 2>&1
  echo "[recosplat] tests exit $?: $(tail -n 1 "$R/tests.log")"
fi
if has speed; then
  extra=(); [[ $SMOKE == 1 ]] && extra=(--n-views 8 64 --reps 1)
  CUDA_VISIBLE_DEVICES=0 reco -m perception.recosplat.speed --scene "$LOCAL/speed/flythrough_tex_s0.npz" \
    --out "$R/speed.json" "${extra[@]}" > "$R/speed.log" 2>&1
  echo "[recosplat] speed exit $?"
fi
if has experiment; then
  fan experiment "$P" reco -m perception.recosplat.experiment --scenes "$SCN" "$LOCAL/room" \
    --out "$R/experiment" --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
  fan experiment_long "$P" reco -m perception.recosplat.experiment --scenes "$LOCAL/long" --out "$R/experiment_long" \
    --n-views 64 128 256 --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
fi
if has anysplat; then
  fan anysplat "$((P > 2 ? 2 : P))" any -m perception.recosplat.anysplat_compare --scenes "$SCN" "$LOCAL/room" \
    --out "$R/anysplat" --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
  fan anysplat_long 1 any -m perception.recosplat.anysplat_compare --scenes "$LOCAL/long" \
    --out "$R/anysplat_long" --n-views 64 128 --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
fi
if has probe; then
  INDEX=$ROOT/src/assets/RE10K/nvs
  reco -m perception.recosplat.fetch re10k --out "$LOCAL/probe_re10k" --assets "$INDEX" --workers 12 \
    --limit "$((SMOKE == 1 ? 1 : 24))" > "$R/fetch_probe_$NODE.log" 2>&1
  fan probe "$P" reco -m perception.recosplat.probe --scenes "$SCN" "$LOCAL/room" \
    --chunks "$LOCAL"/probe_re10k/test/*.torch \
    --protocol "$INDEX/re10k_start_0_distance_None_ctx_64v_tgt_8v_sequential.json" \
    --out "$R/probe_@SHARD@.json" --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
fi
if has float32; then
  for kernel in flash float32; do
    fan "float32_$kernel" "$P" env RECOSPLAT_NO_FLASH="$([[ $kernel == float32 ]] && echo 1 || echo 0)" \
      "$ROOT/venv/bin/python" -m perception.recosplat.experiment --scenes "$SCN" "$LOCAL/room" \
      --pattern "room_s*" "orbit_tex_s*" --n-views 8 64 --out "$R/float32/$kernel" --shard @SHARD@ --num-shards @NUM@ \
      "${LIMIT[@]}"
  done
fi
if has re10k; then
  t0=$SECONDS
  reco -m perception.recosplat.fetch re10k --out "$LOCAL/re10k" --assets "$ROOT/src/assets/RE10K/nvs" \
    --shard "$NODE" --num-shards "$NODES" --workers 12 "${LIMIT[@]}" > "$R/fetch_$NODE.log" 2>&1 ||
    { echo "[recosplat] re10k fetch failed"; exit 1; }
  echo "[recosplat] re10k fetch: $(du -sh "$LOCAL/re10k" | cut -f1) after $((SECONDS - t0)) s"
  # each process reads its own part of the chunks of this node
  one_shard() {
    local s=$1 local_index=$(($1 - NODE * NGPU * P_RE10K)) proto mode
    reco -m perception.recosplat.re10k shard --data "$LOCAL/re10k" --out "$LOCAL/shard_$s" \
      --shard "$local_index" --num-shards "$((NGPU * P_RE10K))"
    cd "$ROOT/src" || return 1
    for proto in ${PROTOCOLS:-re10k_64 re10k_128}; do
      for mode in ${MODES:-posed_calibrated unposed_calibrated}; do
        RE10K_ROOT=$LOCAL/shard_$s reco scripts/evaluate.py dataset=re10k eval="$proto" input_mode="$mode" \
          checkpoint="$ROOT/weights/recosplat.safetensors" output_dir="$R/re10k/shard_$s" eval.num_workers=1 \
          hydra.run.dir="$LOCAL/hydra/$s" || return 1
      done
    done
  }
  fan re10k "$P_RE10K" one_shard @SHARD@
  theirs=$R/re10k/shard_0/recosplat/posed_calibrated/re10k_64/per_scene.json
  if [[ $NODE == 0 && -f $theirs ]]; then  # the code of the lesson against the upstream scores, on the scenes of shard 0
    CUDA_VISIBLE_DEVICES=0 reco -m perception.recosplat.crosscheck --chunk "$LOCAL"/shard_0/test/*.torch \
      --upstream "$theirs" --out "$R/crosscheck.json" \
      --protocol "$ROOT/src/assets/RE10K/nvs/re10k_start_0_distance_None_ctx_64v_tgt_8v_sequential.json" \
      > "$R/crosscheck.log" 2>&1
    echo "[recosplat] crosscheck exit $?"
  fi
fi
awk -F', ' 'NR > 1 {gsub(/ %/, "", $4); s[$2] += $4; n[$2]++; gsub(/ MiB/, "", $5); if ($5 + 0 > m[$2]) m[$2] = $5 + 0}
  END {for (g in s) printf "[recosplat] gpu %s: mean use %.0f %%, peak memory %d MiB\n", g, s[g] / n[g], m[g]}' \
  "$R/gpu_util_$NODE.csv"
