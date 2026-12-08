#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --job-name=genz_lio_lesson
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# LiDAR-inertial odometry after GenZ-LIO (Lee et al., arXiv 2603.16273), headless, CPU only:
# tests, the demo, the five experiments, then the figures.
# Lesson: fundamentals/lidar_inertial_odometry/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/genz_lio_lesson.sh
#   tools/submit.sh --export=ALL,QUICK=1 slurms/genz_lio_lesson.sh                 # smoke test, about 3 minutes
#   tools/submit.sh --export=ALL,ONLY=corridor,lambda slurms/genz_lio_lesson.sh    # some experiments only
#   tools/submit.sh --export=ALL,GENZ_LIO_PYTHON=/path/to/venv/bin/python slurms/genz_lio_lesson.sh
#
# Variables:
#   QUICK             1 runs the smoke test only. Default 0.
#   ONLY              comma list of experiments: corridor,lambda,voxel,controller,plant,search. Default all.
#   SEEDS             seeds for each variant. Default 5.
#   WORKERS           parallel processes. Default SLURM_CPUS_PER_TASK.
#   GENZ_LIO_PYTHON   a Python that has the upstream wheel (pip install genz-lio). When it is set, the job also
#                     runs the upstream program on the same sequences. The wheel is GPL-2.0 and not a part of
#                     this repository.
# Outputs: fundamentals/lidar_inertial_odometry/data/{results.json,upstream_results.json}, figures/0*.png

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
QUICK=${QUICK:-0}
ONLY=${ONLY:-corridor,lambda,voxel,controller,plant,search}
SEEDS=${SEEDS:-5}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_genz_lio_lesson
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one core per worker; also fair timing
LESSON=fundamentals.lidar_inertial_odometry

cd "$REPO"
echo "[genz_lio_lesson] host $(hostname), job ${SLURM_JOB_ID:-local}, workers $WORKERS, quick $QUICK, only $ONLY"
lscpu | grep -E "Model name|^CPU\(s\)" || true
pixi run --frozen -e pora python -m pytest -q -p no:cacheprovider fundamentals/lidar_inertial_odometry
if [[ "$QUICK" == "1" ]]; then
    pixi run --frozen -e pora python -m $LESSON.experiments --workers "$WORKERS" --only "$ONLY" --quick \
        --out "${TMPDIR:-/tmp}/genz_lio_lesson_quick/results_quick.json"
    echo "[genz_lio_lesson] smoke test done"
    exit 0
fi
pixi run --frozen -e pora python -m $LESSON.experiments --workers "$WORKERS" --only "$ONLY" --seeds "$SEEDS"
if [[ -n "${GENZ_LIO_PYTHON:-}" ]]; then
    OMP_NUM_THREADS=4 "$GENZ_LIO_PYTHON" -m $LESSON.oracle --seeds "$SEEDS" --threads 4
    "$GENZ_LIO_PYTHON" -m pytest -q -p no:cacheprovider fundamentals/lidar_inertial_odometry/tests/test_upstream_oracle.py
fi
pixi run --frozen -e pora python -m $LESSON.demo
pixi run --frozen -e pora python -m $LESSON.plots
echo "[genz_lio_lesson] done"
