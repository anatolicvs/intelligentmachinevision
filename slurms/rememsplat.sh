#!/bin/bash
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
# imv-gpu: 80gb  # the job uses all GPUs of the node; the stages tests, scenes and compare fit into 40 GB
#SBATCH --job-name=rememsplat
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The ReMemSplat lesson (perception/rememsplat/README.md), all GPU stages. Submit from the repository root:
#
#   tools/submit.sh slurms/rememsplat.sh                                                   all stages
#   tools/submit.sh --export=ALL,RUN=main,STAGES="tests scenes compare" slurms/rememsplat.sh    some of them
#   tools/submit.sh --array=0-3 --export=ALL,RUN=main,STAGES="v1_256" slurms/rememsplat.sh     one stage on four nodes
#
# A stage of TartanAir that already has rows in the folder of RUN only runs what is missing.
#
# Install once, on a machine with internet:
#   bash perception/rememsplat/install_env.sh
#   bash perception/recosplat/install_env.sh && bash integrations/anysplat/install_env.sh     (only for "compare")
#
# Stages, in this order:
#   tests     pytest of perception/rememsplat/tests with the released weights (GPU 0)
#   demo      the Quickstart of the README: a room as a scene file and as pictures (GPU 0, fetches the depth model)
#   scenes    the model and its parts on MuJoCo streams of 8 to 256 views; the same views four times; a wrong unit
#   first_unit  the streams of 256 views again, with the unit of length from the first chunk only
#   compare   ReCoSplat with poses on the same streams; AnySplat on those of 8 to 64 views, and of 256 views on a GPU
#             with more than 100 GB (perception/recosplat)
#   v2        TartanAir V2, 20 trajectories, 512 input views: the row of the paper
#   v1_256    TartanAir V1, 48 trajectories, 256 input views: every variant (the ablation table of the paper)
#   v1        TartanAir V1, 128 views (54 trajectories) and 512 views (30)
#   v1_all    TartanAir V1, all views of the 54 trajectories (201 to 2803); the longest needs a GPU with more than 100 GB
#   speed     time and memory at 128 to 1024 views, one process on each GPU
#
# The stages v2, v1* and speed need internet on the node. They fetch single trajectories of TartanAir (CC BY 4.0, about
# 60 GB) and the metric depth model (6.8 GB, CC BY-NC 4.0: non-commercial use only) into LOCAL and remove them at the
# end. The ReMemSplat weights have the license CC BY-NC 4.0 too.
#
# Settings: STAGES, RUN (default the job id), SMOKE=1 (very small), SEEDS (16), LONG_SEEDS (8), SCENES_DIR (80-view
# scenes, default $IMV_DATA/anysplat/scenes80), LOCAL (scratch folder on the node, default /dev/shm). Processes for
# each GPU: P (one for 20 GB of GPU memory), P_LONG for streams of more than 64 views, for repeated views and for
# AnySplat (one for 40 GB), P_ALL for v1_all (one for 110 GB).
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
ROOT=${REMEMSPLAT_ROOT:-$IMV_DATA/rememsplat}
RECO=${RECOSPLAT_ROOT:-$IMV_DATA/recosplat}
ANY=${ANYSPLAT_ROOT:-$IMV_DATA/anysplat}
STAGES=${STAGES:-tests demo scenes first_unit compare v2 v1_256 v1 v1_all speed}
RUN=${RUN:-${SLURM_JOB_ID:-local}}
SMOKE=${SMOKE:-0}
R=$ROOT/runs/$RUN
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)
P=${P:-$((MEM / 20000))}
P_LONG=${P_LONG:-$((MEM / 40000))}
P_ALL=${P_ALL:-$((MEM / 110000 > 0 ? MEM / 110000 : 1))}
SEEDS=${SEEDS:-16}
LONG_SEEDS=${LONG_SEEDS:-8}
LOCAL=${LOCAL:-/dev/shm/rememsplat_${USER}_${SLURM_JOB_ID:-local}}
SCN=${SCENES_DIR:-$ANY/scenes80}
JOB=${SLURM_JOB_ID:-local}
NODE=${SLURM_ARRAY_TASK_ID:-0}
NODES=${SLURM_ARRAY_TASK_COUNT:-1}
mkdir -p "$R" "$LOCAL" || exit 1
PORA=$REPO/.pixi/envs/pora/bin/python
export REMEMSPLAT_ROOT=$ROOT TORCH_HOME=$ROOT/torch_home HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYTHONPATH
CORES=$(env -u OMP_NUM_THREADS nproc)
echo "[rememsplat] stages: $STAGES, GPUs: $NGPU, cores: $CORES"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used --format=csv -l 15 > "$R/gpu_util_$JOB.csv" &
SMI=$!
trap 'kill $SMI $(jobs -p) 2>/dev/null; rm -rf "$LOCAL"' EXIT

# The job runs a copy of the lesson code, so an edit in the repository does not change a job in progress.
CODE=$R/code_$JOB
mkdir -p "$CODE/perception" "$CODE/integrations/anysplat"
cp -r perception/rememsplat perception/recosplat "$CODE/perception/" &&
  cp integrations/anysplat/*.py "$CODE/integrations/anysplat/" || exit 1
cp -r "$ROOT/weights" "$LOCAL/weights" || exit 1
export REMEMSPLAT_WEIGHTS=$LOCAL/weights ANYSPLAT_SRC=${ANYSPLAT_SRC:-$REPO/third_party/AnySplat}
LISTS=$ROOT/src/scripts

remem() { "$ROOT/venv/bin/python" "$@"; }
reco() { RECOSPLAT_ROOT=$RECO TORCH_HOME=$RECO/torch_home MKL_THREADING_LAYER=GNU "$RECO/venv/bin/python" "$@"; }
any() { HF_HOME=$ANY/hf_home TORCH_HOME=$ANY/torch_home "$ANY/venv/bin/python" "$@"; }
has() { [[ " $STAGES " == *" $1 "* ]]; }

# fan NAME P CMD...: P copies of CMD on each GPU. @SHARD@ and @NUM@ in CMD become the process index and the count.
fan() {
  local name=$1 p=$2 t0=$SECONDS rc=0 pids=() g k s cmd
  shift 2
  local num=$((NODES * NGPU * p))
  for ((k = 0; k < NGPU * p; k++)); do
    s=$((NODE * NGPU * p + k)) cmd=("${@//@NUM@/$num}")
    CUDA_VISIBLE_DEVICES=$((k % NGPU)) "${cmd[@]//@SHARD@/$s}" > "$R/${name}_$s.log" 2>&1 &
    pids+=($!)
  done
  for k in "${pids[@]}"; do wait "$k" || rc=$?; done
  echo "[rememsplat] $name: $num processes, exit $rc after $((SECONDS - t0)) s"
}

LIMIT=()
ALL_VARIANTS=(chunks spatial generator chunks_refined full)
if [[ $SMOKE == 1 ]]; then LIMIT=(--limit 1); P=1; P_LONG=1; LONG_SEEDS=1; SEEDS=1; fi

# The downloads run beside the first stages.
FETCH=
if [[ " $STAGES " =~ \ (v[12].*|speed)\  ]]; then
  (
    t0=$SECONDS
    f2=768 f1=0 lists=("$LISTS/tartanair_v2_20envs.txt" "$LISTS/tartanair_first3_scenes.txt")
    if [[ $SMOKE == 1 ]]; then
      echo "Prison/Data_easy/P000 907" > "$LOCAL/v2.txt"; echo "hospital/Easy/P002 385" > "$LOCAL/v1.txt"
      lists=("$LOCAL/v2.txt" "$LOCAL/v1.txt")
    fi
    cp "${lists[0]}" "$LOCAL/list_v2.txt"; cp "${lists[1]}" "$LOCAL/list_v1.txt"
    remem -m perception.rememsplat.fetch depth --out "$LOCAL/da3" || exit 1
    if has v2; then
      remem -m perception.rememsplat.fetch tartanair --out "$LOCAL/v2" --list "$LOCAL/list_v2.txt" --frames $f2 --workers 48 || exit 1
    fi
    if [[ " $STAGES " =~ \ (v1.*|speed)\  ]]; then
      [[ $STAGES =~ v1_all|speed ]] || f1=768
      [[ " $STAGES " =~ \ v1(_all)?\ |speed ]] || f1=384
      remem -m perception.rememsplat.fetch tartanair --out "$LOCAL/v1" --list "$LOCAL/list_v1.txt" --frames $f1 --version 1 \
        --workers 48 || exit 1
    fi
    echo "downloads: $(du -sh "$LOCAL" | cut -f1) after $((SECONDS - t0)) s"
  ) > "$R/fetch_$JOB.log" 2>&1 &
  FETCH=$!
fi

if has scenes || has compare || has first_unit; then
  t0=$SECONDS
  if [[ ! -f $SCN/orbit_tex_s0.npz ]]; then
    SCN=$LOCAL/scenes80
    "$PORA" -m integrations.anysplat.scenes --views 80 --coarse --plain --out "$SCN" --seeds $(seq 0 $((SEEDS - 1))) \
      --workers "$((CORES / 2))" > "$R/scenes_$JOB.log" 2>&1
  fi
  "$PORA" -m integrations.anysplat.scenes --views 320 --out "$LOCAL/long" --seeds $(seq 0 $((LONG_SEEDS - 1))) \
    --workers "$((CORES / 2))" >> "$R/scenes_$JOB.log" 2>&1
  "$PORA" -m perception.recosplat.room --views 80 --out "$LOCAL/room" --seeds $(seq 0 $((SEEDS - 1))) \
    --workers "$((CORES / 4))" >> "$R/scenes_$JOB.log" 2>&1
  "$PORA" -m perception.recosplat.room --views 320 --out "$LOCAL/long" --seeds $(seq 0 $((LONG_SEEDS - 1))) \
    --workers "$((CORES / 4))" >> "$R/scenes_$JOB.log" 2>&1
  echo "[rememsplat] $(ls "$SCN" "$LOCAL/room" "$LOCAL/long" | grep -c npz) scene files after $((SECONDS - t0)) s"
fi

cd "$CODE" || exit 1
if has tests; then
  CUDA_VISIBLE_DEVICES=0 remem -m pytest -q perception/rememsplat/tests > "$R/tests_$JOB.log" 2>&1
  echo "[rememsplat] tests exit $?: $(tail -n 1 "$R/tests_$JOB.log")"
fi
if has demo; then
  {
    D=$LOCAL/demo
    "$PORA" -m perception.recosplat.room --out "$D" --seeds 0 --views 80 &&
      remem -m perception.rememsplat.demo --scene "$D/room_s0.npz" --out "$R/demo/room" &&
      remem -m perception.rememsplat.demo --scene "$D/room_s0.npz" --export "$D/room" &&
      remem -m perception.rememsplat.fetch depth --out "$LOCAL/da3" &&
      remem -m perception.rememsplat.demo --transforms "$D/room/transforms.json" --depth-model "$LOCAL/da3" \
        --out "$R/demo/pictures"
  } > "$R/demo_$JOB.log" 2>&1
  echo "[rememsplat] demo exit $?"
fi
if has scenes; then
  fan scenes "$P" remem -m perception.rememsplat.experiment --scenes "$SCN" "$LOCAL/room" --out "$R/scenes" \
    --variants "${ALL_VARIANTS[@]}" --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
  fan scenes_long "$P_LONG" remem -m perception.rememsplat.experiment --scenes "$LOCAL/long" --out "$R/scenes_long" \
    --n-views 64 128 256 --variants "${ALL_VARIANTS[@]}" --track --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
  fan laps "$P_LONG" remem -m perception.rememsplat.experiment --scenes "$SCN" "$LOCAL/room" --out "$R/laps" --track \
    --pattern "room_s*" "orbit_tex_s*" "flythrough_tex_s*" --n-views 48 --laps 4 --variants "${ALL_VARIANTS[@]}" \
    --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
  fan unit "$P" remem -m perception.rememsplat.experiment --scenes "$SCN" "$LOCAL/room" --out "$R/unit" \
    --pattern "room_s*" "orbit_tex_s*" "flythrough_tex_s*" --n-views 64 --scale-factors 0.25 0.5 0.8 1 1.25 2 4 \
    --variants generator full --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
fi
if has first_unit; then
  fan first_unit "$P_LONG" remem -m perception.rememsplat.experiment --scenes "$LOCAL/long" --out "$R/first_unit" \
    --n-views 256 --unit-views 24 --variants generator full --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
fi
if has compare; then
  fan reco "$P" reco -m perception.recosplat.experiment --scenes "$SCN" "$LOCAL/room" --out "$R/reco" \
    --modes posed_calibrated --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
  fan reco_long "$P" reco -m perception.recosplat.experiment --scenes "$LOCAL/long" --out "$R/reco_long" \
    --modes posed_calibrated --n-views 64 128 256 --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
  fan any "$P_LONG" any -m perception.recosplat.anysplat_compare --scenes "$SCN" "$LOCAL/room" \
    --out "$R/any" --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
  if ((MEM > 100000)); then  # AnySplat sees all 256 views at once and needs more than 80 GB
    fan any_long 1 any -m perception.recosplat.anysplat_compare --scenes "$LOCAL/long" --out "$R/any_long" \
      --n-views 256 --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
  fi
fi
if [[ -n $FETCH ]]; then
  wait "$FETCH" || { echo "[rememsplat] downloads failed: $R/fetch_$JOB.log"; exit 1; }
  echo "[rememsplat] $(tail -n 1 "$R/fetch_$JOB.log")"
fi
bench() {  # bench NAME P VERSION FRAMES VARIANTS [options]
  local name=$1 p=$2 version=$3 frames=$4 variants=$5
  shift 5
  # shellcheck disable=SC2086  # two lists of words
  fan "$name" "$p" remem -m perception.rememsplat.benchmark --version "$version" --data "$LOCAL/v$version" \
    --list "$LOCAL/list_v$version.txt" --depth-model "$LOCAL/da3" --cache "$LOCAL/depth" --out "$R/$name" \
    --frames $frames --variants $variants --shard @SHARD@ --num-shards @NUM@ "$@" "${LIMIT[@]}"
}
if has v2; then bench v2 "$P_LONG" 2 768 "generator full full_history48" --renders; fi
if has v1_256; then bench v1_256 "$P_LONG" 1 384 "${ALL_VARIANTS[*]} full_history48 full_steps1 full_steps2"; fi
if has v1; then bench v1 "$P_LONG" 1 "192 768" "generator full full_history48"; fi
if has v1_all; then bench v1_all "$P_ALL" 1 0 "generator full_history96"; fi
if has speed; then
  # four trajectories with at least 1536 frames; the list of the smoke test holds none of them and stays as it is
  grep -E "^(oldtown/Easy/P000|neighborhood/Easy/P001|seasonsforest_winter/Easy/P000|office/Easy/P002) " \
    "$LOCAL/list_v1.txt" > "$LOCAL/list_speed.txt" || cp "$LOCAL/list_v1.txt" "$LOCAL/list_speed.txt"
  fan speed 1 remem -m perception.rememsplat.benchmark --version 1 --data "$LOCAL/v1" --list "$LOCAL/list_speed.txt" \
    --depth-model "$LOCAL/da3" --cache "$LOCAL/depth" --out "$R/speed" --frames 192 384 768 1536 \
    --variants generator full full_history48 --shard @SHARD@ --num-shards @NUM@ "${LIMIT[@]}"
fi
awk -F', ' 'NR > 1 {gsub(/ %/, "", $4); s[$2] += $4; n[$2]++; gsub(/ MiB/, "", $5); if ($5 + 0 > m[$2]) m[$2] = $5 + 0}
  END {for (g in s) printf "[rememsplat] gpu %s: mean use %.0f %%, peak memory %d MiB\n", g, s[g] / n[g], m[g]}' \
  "$R/gpu_util_$JOB.csv"
