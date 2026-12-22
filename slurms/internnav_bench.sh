#!/bin/bash
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
# imv-gpu: default  # any node with 1 or more GPUs; the script uses every GPU and every core of the node
#SBATCH --job-name=internnav_bench
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The InternData-N1 benchmark of integrations/internnav/README.md, on one node.
#   1. Frozen features for every frame of the downloaded subset, one process per GPU: ResNet-18 (images only) and
#      CLIP ViT-B/32 (images and instructions). Existing feature files are kept.
#   2. Task A (VLN-CE next action): 6 variants x 5 seeds. Task B (VLN-N1 waypoints): 5 variants x 5 seeds.
#      One process per variant and seed, spread over the GPUs. The models are small, so several share a GPU.
#   3. Merge the result files into integrations/internnav/results/{ce,n1}_benchmark.json.
# TensorBoard: $TENSORBOARD_ROOT/internnav/. nvidia-smi samples every GPU each 30 s into the run folder.
#
# Prerequisites: bash integrations/internnav/install.sh (environment, data subset, unpacking).
# Submit from the repository root:   tools/submit.sh slurms/internnav_bench.sh
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO" || exit 1
source tools/env.sh || exit 1
PY=$IMV_DATA/internnav/venv/bin/python
SRC=$IMV_DATA/interndata_n1/extracted
FEAT=$IMV_DATA/internnav/features
RUN=$IMV_DATA/internnav/runs/${SLURM_JOB_ID:-local}
mkdir -p "$RUN" "$FEAT"
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export TORCH_HOME=${TORCH_HOME:-$IMV_DATA/internnav/torch_home}
export HF_HOME=${HF_HOME_INTERNNAV:-$IMV_DATA/internnav/hf_home}
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NGPU" -ge 1 ] || { echo "[internnav] no GPU" >&2; exit 2; }
echo "[internnav] $(date +%T) node $(hostname -s | cut -c1-3)..., $NGPU GPUs, $(nproc) cores"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 30 > "$RUN/gpu_util.csv" &
SMI=$!
WORKERS=$(( $(nproc) / NGPU ))

echo "[internnav] $(date +%T) stage 1: features"
for bb in resnet18 clip; do
  suffix=""; [ "$bb" = clip ] && suffix=_clip
  pids=()
  for ((g = 0; g < NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=$g $PY -m integrations.internnav.features ce --backbone $bb --src "$SRC/vln_ce_r2r" \
        --out "$FEAT/ce$suffix" --settings 125cm_0deg 60cm_30deg --shard "$g/$NGPU" --workers "$WORKERS" \
        > "$RUN/features_ce${suffix}_$g.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || { echo "[internnav] feature process failed, see $RUN" >&2; exit 3; }; done
  CUDA_VISIBLE_DEVICES=0 $PY -m integrations.internnav.features n1 --backbone $bb --src "$SRC/vln_n1_replica_zed" \
      --out "$FEAT/n1$suffix" --workers "$(nproc)" > "$RUN/features_n1$suffix.log" 2>&1 \
      || { echo "[internnav] n1 features failed" >&2; exit 3; }
done

echo "[internnav] $(date +%T) stage 2: training and evaluation"
jobs_list=()
for v in full no_text no_vision no_depth clip_full clip_no_text; do for s in 0 1 2 3 4; do jobs_list+=("ce $v $s"); done; done
for v in full no_text no_vision clip_full clip_no_text; do for s in 0 1 2 3 4; do jobs_list+=("n1 $v $s"); done; done
PAR=$(( NGPU * 4 ))
export OMP_NUM_THREADS=$(( $(nproc) / PAR > 0 ? $(nproc) / PAR : 1 ))
i=0
for item in "${jobs_list[@]}"; do
  read -r task v s <<< "$item"
  g=$(( i % NGPU ))
  flag=--variants; [ "$task" = n1 ] && flag=--variants-n1
  save=""; [[ $v == full || $v == clip_full ]] && [ "$s" = 0 ] && save=--save
  CUDA_VISIBLE_DEVICES=$g $PY -m integrations.internnav.bench "$task" $flag "$v" --seeds "$s" $save \
      --run-name "${SLURM_JOB_ID:-local}" --out "$RUN/${task}_${v}_${s}.json" > "$RUN/${task}_${v}_${s}.log" 2>&1 &
  i=$((i + 1))
  while [ "$(jobs -rp | wc -l)" -gt "$PAR" ]; do sleep 5; done
done
wait_fail=0
for p in $(jobs -rp); do [ "$p" = "$SMI" ] && continue; wait "$p" || wait_fail=1; done
ls "$RUN"/ce_*.json "$RUN"/n1_*.json >/dev/null 2>&1 || { echo "[internnav] no result files" >&2; exit 4; }

echo "[internnav] $(date +%T) stage 3: merge"
$PY -m integrations.internnav.bench merge integrations/internnav/results/ce_benchmark.json "$RUN"/ce_*.json || exit 5
$PY -m integrations.internnav.bench merge integrations/internnav/results/n1_benchmark.json "$RUN"/n1_*.json || exit 5
kill "$SMI" 2>/dev/null
n_ce=$(ls "$RUN"/ce_*.json | wc -l); n_n1=$(ls "$RUN"/n1_*.json | wc -l)
echo "[internnav] $(date +%T) done: $n_ce of 30 task A runs, $n_n1 of 25 task B runs (a failed run leaves no file)"
exit $wait_fail
