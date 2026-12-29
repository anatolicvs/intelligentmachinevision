#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=r2s_openarm
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# OpenArm in a scene from a video (real2sim2real/openarm/README.md). Submit from the repository root:
#
#   sbatch real2sim2real/slurms/r2s_openarm.sh                                   # synthetic test video, made in the job
#   sbatch --export=ALL,VIDEO=$HOME/my_room.mp4,LABELS="wooden table|red mug",TARGET=mug real2sim2real/slurms/r2s_openarm.sh
#
# LABELS: the table first, then the objects, separated by "|". TABLE_HEIGHT: your table in metres; with --no-floor it sets the floor.
# NO_FLOOR=1 if the video never shows the floor. FROM_STAGE=PLUGIN reruns from that stage (keep R2S_RUNS and VIDEO).
# The GPU stages (metric depth, splat, masks) need one GPU; the other GPUs of the node stay free for a second video in the same job (VIDEO2, LABELS2, TARGET2).
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=$IMV_DATA/real2sim2real/envs/core/bin/python
export MUJOCO_GL=egl PYTHONPATH=$REPO
export HF_HOME=${HF_HOME:-$IMV_DATA/hf_home} TORCH_HOME=${TORCH_HOME:-$IMV_DATA/real2sim2real/torch_home}
R=${R2S_RUNS:-$IMV_DATA/real2sim2real/runs/openarm_${SLURM_JOB_ID:-local}}
mkdir -p "$R"
nvidia-smi -L
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$R/gpu_util.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

run_one() {  # video labels target out
  local video=$1 labels=$2 target=$3 out=$4
  IFS='|' read -r -a lab <<< "$labels"
  "$PY" -m real2sim2real.openarm.run --video "$video" ${lab:+--labels "${lab[@]}"} ${target:+--target "$target"} \
    --scene "$R/scenes/$(basename "${video%.*}")" --out "$out" --table-height "${TABLE_HEIGHT:-0.75}" \
    ${FROM_STAGE:+--from-stage "$FROM_STAGE"} ${NO_FLOOR:+--no-floor}
}

if [[ -z ${VIDEO:-} ]]; then
  VIDEO=$R/tabletop_synthetic.mp4
  "$PY" -m real2sim2real.openarm.synthetic_video --out "$VIDEO" --frames "${FRAMES:-60}"
  OUT=${OUT:-real2sim2real/results/openarm_video_synthetic.json}
fi
run_one "$VIDEO" "${LABELS:-}" "${TARGET:-}" "${OUT:-$R/openarm_summary.json}" &
PIDS=($!)
if [[ -n ${VIDEO2:-} ]]; then
  CUDA_VISIBLE_DEVICES=1 run_one "$VIDEO2" "${LABELS2:-}" "${TARGET2:-}" "$R/openarm_summary_2.json" &
  PIDS+=($!)
fi
for pid in "${PIDS[@]}"; do wait "$pid"; done  # not a bare `wait`: it would also wait for the nvidia-smi logger
echo "[r2s_openarm] done $(date -Is)"
