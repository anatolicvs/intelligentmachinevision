#!/bin/bash
#SBATCH --time=0-05:00:00
#SBATCH --nodes=1
# GPU: uses all GPUs of the node (4 GPUs with 80 GB or more for the 14B model)
#SBATCH --job-name=artifixer_bench
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# ArtiFixer benchmark of real2sim2real (real2sim2real/experiments/artifixer_bench.py). Submit from the repository root:
#
#   sbatch real2sim2real/slurms/artifixer_bench.sh
#   sbatch --export=ALL,STAGES="eval" real2sim2real/slurms/artifixer_bench.sh
#
# Install once, on a machine with internet:
#   WITH_14B=1 bash real2sim2real/envs/artifixer.sh
#   # scene folders (CPU, gsplat environment):
#   $IMV_DATA/real2sim2real/envs/gsplat/bin/python -m real2sim2real.experiments.artifixer_bench scene
#   $IMV_DATA/real2sim2real/envs/gsplat/bin/python -m real2sim2real.experiments.artifixer_bench scene --dataset mipnerf360
#
# Stages (STAGES, default "prep chains eval"):
#   prep    upstream scene preparation of each scene, one scene per GPU (3DGUT splat, renders, caption);
#           GPUs left over run the upstream quick start on the smoke scene (SMOKE_SCENE, all frames, 1.3B and 14B)
#   chains  for each (scene, model, seed): ArtiFixer -> ArtiFixer3D -> ArtiFixer3D+; PER_GPU chains share one GPU
#           (default 2 on a 141 GB H200: one 14B chain and one 1.3B chain, about 90 GB + 25 GB at the peak;
#           on 80 GB GPUs set PER_GPU=1 and RECOMPUTE_KV=1: the 14B model then drops the reference-view cache)
#   eval    PSNR, SSIM, LPIPS of every method -> real2sim2real/results/artifixer_bench_<scene id>.json
# TensorBoard: the 3DGUT runs of prep and ArtiFixer3D write event files; they are linked to
# $TENSORBOARD_ROOT/real2sim2real/artifixer_<scene id>_<run>_<job id>.
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
STAGES=${STAGES:-"prep chains eval"}
SCENES=${SCENES:-"eyeful mipnerf360"}
TAGS=${TAGS:-"14b 1p3b"}
SEEDS=${SEEDS:-"42 43"}
PER_GPU=${PER_GPU:-2}
KV=""; [[ ${RECOMPUTE_KV:-0} == 1 ]] && KV="--recompute-kv"
SMOKE_SCENE=${SMOKE_SCENE:-$IMV_DATA/artifixer/smoke/kitchen_vggt}
# Metres per COLMAP unit of the smoke scene (its metric.mono_depth stage); the upstream MoGe-2 weights are gone.
SMOKE_SCALE=${SMOKE_SCALE:-0.18594109631081351}
AF=$IMV_DATA/real2sim2real/envs/artifixer/bin/python
export PYTHONPATH=$REPO ARTIFIXER_ROOT=$IMV_DATA/artifixer
# Online on purpose: transformers checks optional files (tokenizer config) on the Hub; offline it fails on them.
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export TORCH_HOME=${TORCH_HOME:-$IMV_DATA/real2sim2real/torch_home}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
JOB=${SLURM_JOB_ID:-local}
R=$IMV_DATA/artifixer/runs/job_$JOB
mkdir -p "$R"
NGPU=$(nvidia-smi -L | wc -l)
nvidia-smi -L
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 30 > "$R/gpu_util.csv" &
SMI=$!
( while true; do echo "$(date -Is) $(cut -d' ' -f1-3 /proc/loadavg)"; sleep 30; done ) > "$R/cpu_load.log" &
LOAD=$!
trap 'kill $SMI $LOAD 2>/dev/null || true' EXIT

model_args() {  # tag -> checkpoint and base model
  case $1 in
    1p3b) echo "--tag 1p3b --checkpoint $IMV_DATA/artifixer/checkpoints/artifixer-1.3b.pt --model-id Wan-AI/Wan2.1-T2V-1.3B-Diffusers" ;;
    14b) echo "--tag 14b --checkpoint $IMV_DATA/artifixer/checkpoints/artifixer-14b.pt --model-id Wan-AI/Wan2.1-T2V-14B-Diffusers" ;;
    *) echo "unknown tag $1" >&2; return 2 ;;
  esac
}
bench() { "$AF" -m real2sim2real.experiments.artifixer_bench "$@"; }
scene_id() { if [[ $1 == eyeful ]]; then echo eyeful_kitchen; else echo "mip360_${MIP_SCENE:-kitchen}"; fi; }

link_tb() {  # scene, run name: link the 3DGUT event files of one bench folder into TensorBoard
  local sid; sid=$(scene_id "$1")
  local dst=$TENSORBOARD_ROOT/real2sim2real/artifixer_${sid}_$2_$JOB
  mkdir -p "$dst"
  find "$IMV_DATA/artifixer/bench/$sid" -path "*$3*" -name 'events.out.tfevents.*' -exec ln -sf {} "$dst/" \; || true
}

chain() {  # gpu, scene, tag, seed
  local gpu=$1 scene=$2 tag=$3 seed=$4
  local args; args="--dataset $scene $(model_args "$tag") --seed $seed $KV"
  echo "[chain] gpu $gpu $scene $tag seed $seed start $(date -Is)"
  CUDA_VISIBLE_DEVICES=$gpu bench fix $args \
    && CUDA_VISIBLE_DEVICES=$gpu bench distill $args \
    && CUDA_VISIBLE_DEVICES=$gpu bench plus $args \
    && link_tb "$scene" "${tag}_seed$seed" "artifixer3d/${tag}_seed$seed"
  echo "[chain] gpu $gpu $scene $tag seed $seed end $(date -Is) status $?"
}

for stage in $STAGES; do
  echo "[artifixer_bench] stage $stage $(date -Is)"
  case $stage in
    prep)
      pids=(); g=0
      for scene in $SCENES; do
        CUDA_VISIBLE_DEVICES=$g bench prep --dataset "$scene" > "$R/prep_$scene.log" 2>&1 &
        pids+=($!); g=$((g + 1))
      done
      # Upstream quick start on the smoke scene (all photos are anchors, all frames): one model per free GPU.
      for tag in 1p3b 14b; do
        if (( g < NGPU )) && [[ -d $SMOKE_SCENE ]]; then
          read -r -a ma <<< "$(model_args $tag)"
          CUDA_VISIBLE_DEVICES=$g "$AF" -m real2sim2real.experiments.artifixer_smoke --scene "$SMOKE_SCENE" \
            --checkpoint "${ma[3]}" --model-id "${ma[5]}" --tag "$tag" --metric-scale "$SMOKE_SCALE" \
            > "$R/smoke_$tag.log" 2>&1 &
          pids+=($!); g=$((g + 1))
        fi
      done
      fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
      for scene in $SCENES; do link_tb "$scene" prep "prep/"; done
      (( fail == 0 )) || { echo "prep failed; see $R/*.log" >&2; exit 1; } ;;
    chains)
      # PER_GPU chains on each GPU; with TAGS "14b 1p3b" and PER_GPU 2 each GPU gets one 14B and one 1.3B chain.
      jobs=()
      for scene in $SCENES; do for seed in $SEEDS; do for tag in $TAGS; do jobs+=("$scene $tag $seed"); done; done; done
      pids=(); k=0
      for j in "${jobs[@]}"; do
        read -r scene tag seed <<< "$j"
        gpu=$(( (k / PER_GPU) % NGPU ))
        chain "$gpu" "$scene" "$tag" "$seed" > "$R/chain_${scene}_${tag}_${seed}.log" 2>&1 &
        pids+=($!); k=$((k + 1))
        # More chains per GPU would exceed the memory of the 14B model: wait for a full round.
        if (( k % (PER_GPU * NGPU) == 0 )); then for p in "${pids[@]}"; do wait "$p" || true; done; pids=(); fi
      done
      for p in "${pids[@]}"; do wait "$p" || true; done ;;
    eval)
      for scene in $SCENES; do
        CUDA_VISIBLE_DEVICES=0 bench eval --dataset "$scene" > "$R/eval_$scene.log" 2>&1
        tail -n 12 "$R/eval_$scene.log"
      done ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo "[artifixer_bench] done $(date -Is)"
