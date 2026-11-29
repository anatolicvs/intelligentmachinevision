#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxcpu
#SBATCH --job-name=landmark_slam
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# FastSLAM 1.0 against EKF-SLAM (Freiburg Robotics SS23, sheet 09, lectures 13-14), headless, CPU only:
# tests, the sheet 09 demo on the course data, then the experiments (about 5,000 runs, 200 seeds per main variant).
# Lesson: fundamentals/landmark_slam/README.md. Submit from the repository root:
#
#   sbatch slurms/landmark_slam.sh
#   sbatch --export=ALL,QUICK=1 slurms/landmark_slam.sh               # smoke test: 4 seeds per variant
#   sbatch --export=ALL,ONLY=main,particles slurms/landmark_slam.sh   # some experiments only (merged into the JSON)
#
# Variables:
#   QUICK     1 runs the smoke test only. Default 0.
#   ONLY      comma list of experiments: course,main,noise,particles,degeneracy,unknown_da,scaling. Default all.
#   WORKERS   parallel processes. Default SLURM_CPUS_PER_TASK (32).
# Outputs: fundamentals/landmark_slam/figures/{landmark_slam_results.json, 0*.png}
# The course data is private (third_party/_web/freiburg_ss23/, gitignored). Without it the course parts skip.

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
QUICK=${QUICK:-0}
ONLY=${ONLY:-course,main,noise,particles,degeneracy,unknown_da,scaling}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_landmark_slam
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one core per worker; also fair timing

source /etc/profile.d/modules.sh
module load maxwell pixi
cd "$REPO"
echo "[landmark_slam] host $(hostname), job ${SLURM_JOB_ID:-local}, workers $WORKERS, quick $QUICK, only $ONLY"
lscpu | grep -E "Model name|^CPU\(s\)" || true
pixi run --frozen -e pora python -m pytest -q -p no:cacheprovider fundamentals/landmark_slam
pixi run --frozen -e pora python -m fundamentals.landmark_slam.demo
pixi run --frozen -e pora python -m fundamentals.landmark_slam.demo --fitted
pixi run --frozen -e pora python -m fundamentals.landmark_slam.demo --sim 0
if [[ "$QUICK" == "1" ]]; then
    pixi run --frozen -e pora python -m fundamentals.landmark_slam.experiments --workers "$WORKERS" --only "$ONLY" --quick \
        --out "${TMPDIR:-/tmp}/landmark_slam_quick/landmark_slam_results.json"
else
    pixi run --frozen -e pora python -m fundamentals.landmark_slam.experiments --workers "$WORKERS" --only "$ONLY"
fi
echo "[landmark_slam] done"
