#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# imv-gpu: default  # one node with GPUs; first all GPUs play episodes, then one process measures latency alone
#SBATCH --job-name=offline_to_online_deploy
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Deployment of the trained offline-to-online policies in the OGBench MuJoCo tasks, after the wave3 stage of
# slurms/offline_to_online.sh. Lesson: reinforcement_learning/offline_to_online/README.md. From the repository root:
#
#   tools/submit.sh --test-only slurms/offline_to_online_deploy.sh
#   tools/submit.sh slurms/offline_to_online_deploy.sh
#
# Steps:
#   1. report.py: tables and figures of all stages into the lesson folder (results/).
#   2. Every run of the final comparison (RUNS/s3_compare): EPISODES new episodes from the seeds 100000 and up,
#      JOBS_PER_GPU runs on each GPU at the same time. Videos only for the runs of training seed VIDEO_SEED.
#   3. Latency: one run of each method, one process on the node, first on GPU 0, then on one CPU thread.
#   4. The rows of the deployment table (results/deploy.json) and one GIF for each method (media/).
#
# Variables:
#   O2O           data folder. Default: $IMV_DATA/offline_to_online
#   RUNS          runs of the training stages. Default: $O2O/runs/main
#   OUT           videos and per-run results. Default: $O2O/deploy/<job id>
#   EPISODES      episodes for each run in step 2. Default: 50 (8 seeds x 50 = 400 episodes for each method)
#   JOBS_PER_GPU  runs on each GPU at the same time in step 2. Default: 8
#   VIDEO_SEED    training seed whose runs get two videos. Default: 2
#   LAT_EPISODES  episodes for the latency of each method in step 3. Default: 3

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"

LESSON=$REPO/reinforcement_learning/offline_to_online
O2O=${O2O:-$IMV_DATA/offline_to_online}
RUNS=${RUNS:-$O2O/runs/main}
JOB=${SLURM_JOB_ID:-local}
OUT=${OUT:-$O2O/deploy/$JOB}
PY=$O2O/venv/bin/python
[[ -x $PY ]] || { echo "missing $PY: build the environment first (README, Setup)"; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=disabled MUJOCO_GL=egl
export OGBENCH_DATA_DIR=$O2O/ogbench_data
mkdir -p "$OUT" || exit 1
{
  echo "job $JOB"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1
} | tee "$OUT/node.txt"

echo "== $(date +%T) 1. report"
"$PY" "$LESSON/report.py" --runs "$RUNS" --out "$LESSON/results" || exit 1

# Finished runs of the final comparison: done.json and agent.pt.
DIRS=()
for d in "$RUNS"/s3_compare/*/; do
  [[ -f $d/done.json && -f $d/agent.pt ]] && DIRS+=("$d")
done
echo "== $(date +%T) 2. ${#DIRS[@]} runs, ${EPISODES:-50} episodes each"
"$PY" "$LESSON/deploy.py" --run_dir "${DIRS[@]}" --episodes "${EPISODES:-50}" --jobs_per_gpu "${JOBS_PER_GPU:-8}" \
  --video_seed "${VIDEO_SEED:-2}" --out "$OUT/fresh" || exit 1

# One run of each method (training seed VIDEO_SEED); nothing else runs on the node now.
LAT=()
for d in "${DIRS[@]}"; do
  [[ $(basename "$d") == *_sd${VIDEO_SEED:-2}_* ]] && LAT+=("$d")
done
echo "== $(date +%T) 3. latency of ${#LAT[@]} runs"
CUDA_VISIBLE_DEVICES=0 "$PY" "$LESSON/deploy.py" --run_dir "${LAT[@]}" --episodes "${LAT_EPISODES:-3}" \
  --video_episodes 0 --out "$OUT/latency_gpu" > "$OUT/latency_gpu.log" 2>&1 || exit 1
CUDA_VISIBLE_DEVICES= "$PY" "$LESSON/deploy.py" --run_dir "${LAT[@]}" --episodes "${LAT_EPISODES:-3}" \
  --video_episodes 0 --device cpu --threads 1 --out "$OUT/latency_cpu" > "$OUT/latency_cpu.log" 2>&1 || exit 1

echo "== $(date +%T) 4. table rows and GIFs"
"$PY" "$LESSON/deploy.py" --summarize "$OUT/fresh" --latency "$OUT/latency_gpu" "$OUT/latency_cpu" \
  --results "$LESSON/results/deploy.json" --media "$LESSON/media"
echo "== $(date +%T) done"
