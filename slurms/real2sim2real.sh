#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# imv-gpu: default  # uses all GPUs of the node
#SBATCH --job-name=real2sim2real
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# GPU stages of the Real-to-Sim-to-Real testbed (real2sim2real/README.md). Submit from the repository root:
#
#   tools/submit.sh slurms/real2sim2real.sh
#   tools/submit.sh --export=ALL,STAGES="recon_sweep",SEEDS=8 slurms/real2sim2real.sh
#
# Install once, on a machine with internet:
#   bash real2sim2real/envs/core.sh && bash real2sim2real/envs/gsplat.sh
#
# Stages:
#   tests        pytest of real2sim2real/tests (core environment; EGL rendering)
#   recon_sweep  gsplat on the synthetic tabletop: dense depth loss on and off x SEEDS seeds, all GPUs
#   public_scan  the full chain on a public scan without ARKit or LiDAR (third_party/vggt/examples/kitchen)
#   bench_ours   our fits for the SpAItial benchmark (experiments/spaitial_bench.py; run fetch and prepare first)
#   bench_eval   test views of both methods (experiments/spaitial_bench_eval.py; after collect and bench_ours)
#
#   tools/submit.sh --time=04:00:00 --export=ALL,STAGES="bench_ours bench_eval" slurms/real2sim2real.sh
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
source tools/env.sh
STAGES=${STAGES:-"tests recon_sweep"}
PY=$IMV_DATA/real2sim2real/envs/core/bin/python
GPY=$IMV_DATA/real2sim2real/envs/gsplat/bin/python
BENCH=${BENCH:-$IMV_DATA/real2sim2real/bench_eyeful}
export MUJOCO_GL=egl PYTHONPATH=$REPO TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export HF_HOME=${HF_HOME:-$IMV_DATA/hf_home} TORCH_HOME=${TORCH_HOME:-$IMV_DATA/real2sim2real/torch_home}
R=${R2S_RUNS:-$IMV_DATA/real2sim2real/runs/job_${SLURM_JOB_ID:-local}}
mkdir -p "$R"
nvidia-smi -L
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$R/gpu_util.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
for stage in $STAGES; do
  echo "[real2sim2real] stage $stage $(date -Is)"
  case $stage in
    tests) "$PY" -m pytest real2sim2real/tests -q -p no:cacheprovider ;;
    recon_sweep) "$PY" -m real2sim2real.experiments.recon_sweep --root "$R/recon" --seeds "${SEEDS:-4}" \
        --steps "${STEPS:-7000}" --per-gpu "${PER_GPU:-2}" ;;
    public_scan) "$PY" -m real2sim2real.experiments.public_scan --root "$R/public_scan" ;;
    bench_ours) "$PY" -m real2sim2real.experiments.spaitial_bench ours --root "$BENCH" --steps "${STEPS:-30000}" \
        --seeds "${SEEDS:-2}" ;;
    bench_eval) "$GPY" -m real2sim2real.experiments.spaitial_bench_eval --root "$BENCH" ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo "[real2sim2real] done $(date -Is)"
