#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
# imv-gpu: default  # uses all GPUs of the node; several episode workers share one GPU
#SBATCH --job-name=r2s_softbody_eval
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Soft-body policy evaluation of real2sim2real (real2sim2real/softbody_eval/, upstream real2sim-eval, MIT).
# Submit from the repository root after the one-time install and download:
#
#   bash real2sim2real/softbody_eval/install_env.sh
#   $R2SE/venv/bin/python -m real2sim2real.softbody_eval.fetch --set rope --set pusht
#   tools/submit.sh slurms/r2s_softbody_eval.sh                              # both tasks, grid start states
#   tools/submit.sh --export=ALL,TASKS=rope,PER_GPU=3 slurms/r2s_softbody_eval.sh
#
# Smoke test (2 episodes of one checkpoint, about 10 min):
#   tools/submit.sh --time=0-01:00:00 --export=ALL,TASKS=rope,ROPE_STEPS=007000,EPISODES=2,TAG=smoke slurms/r2s_softbody_eval.sh
# TASKS (default "rope pusht"): rope = ACT checkpoints 300 to 7000 on the 27 grid states of rope routing;
# pusht = DP checkpoints 1000 to 7000 on the 16 grid states of T-block pushing (Figure 4 of the paper).
# Then report.py writes real2sim2real/softbody_eval/results/softbody_eval.json.
# TensorBoard: $TENSORBOARD_ROOT/real2sim2real/softbody_eval_<task>_<policy>_grid.
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
source tools/env.sh
TASKS=${TASKS:-"rope pusht"}
PER_GPU=${PER_GPU:-0}  # 0: one worker for each episode of a checkpoint, spread over the GPUs
R2SE=${R2SE:-$IMV_DATA/real2sim_eval}
PY=$R2SE/venv/bin/python
JOB=${SLURM_JOB_ID:-local}
OUT=${OUT:-$R2SE/runs/$JOB}
export R2SE PYTHONPATH=$REPO TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export HF_HOME=$R2SE/hf_home WARP_CACHE_PATH=$R2SE/warp_cache OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
mkdir -p "$OUT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee "$OUT/gpus.csv"
# GPU use log every 30 s, for the report (owner rule: use the whole node).
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$OUT/gpu_util.csv" &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT
for T in $TASKS; do
  case $T in
    rope)  POL=act-insert-rope; STEPS=${ROPE_STEPS:-"000300 000500 000700 001000 004000 007000"} ;;
    pusht) POL=dp-pusht;        STEPS=${PUSHT_STEPS:-"001000 003000 005000 007000"} ;;
    *) echo "unknown task $T"; exit 2 ;;
  esac
  N=$([[ $T == rope ]] && echo 27 || echo 16)
  [[ ${EPISODES:-0} != 0 ]] && N=$EPISODES
  NG=$(echo "$GPUS" | tr ',' '\n' | wc -l)
  PG=$PER_GPU; [[ $PG == 0 ]] && PG=$(( (N + NG - 1) / NG ))
  # Each worker needs about 1.7 GB of GPU memory (smoke job 26326980), so many fit on one GPU.
  "$PY" -m real2sim2real.softbody_eval.run_eval --task "$T" --policy "$POL" --steps $STEPS \
    --out "$OUT/$T" --gpus "$GPUS" --per-gpu "$PG" --tag "${TAG:-grid}" --episodes "${EPISODES:-0}"
done
[[ ${TAG:-grid} == grid ]] && "$PY" -m real2sim2real.softbody_eval.report --runs "$OUT" --job "$JOB"
echo done
