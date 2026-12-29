#!/bin/bash
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --job-name=r2s_rl_planner
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Baseline for the learned lift policy (real2sim2real/rl): the planner with a preview, on the same places. CPU only.
#
#   sbatch real2sim2real/slurms/r2s_rl_planner.sh
#
# Install once, with internet: bash real2sim2real/envs/mmp.sh
# Variables: SCENE (robot stage of a scene), EPISODES (target places), RESULTS.
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
R2S=$IMV_DATA/real2sim2real
CODE=$R2S/rl/runs/planner_${SLURM_JOB_ID:-local}   # own copy of the code: later edits do not change this job
mkdir -p "$CODE" && cp -r real2sim2real "$CODE"/
export PYTHONPATH=$CODE MUJOCO_GL=egl
unset OMP_NUM_THREADS OMP_THREAD_LIMIT
echo "[rl_planner] $(nproc) cores, $(date -Is)"
"$R2S/envs/mmp/bin/python" -m real2sim2real.rl.planner_baseline --episodes "${EPISODES:-200}" \
  --robot-dir "${SCENE:-$R2S/openarm_release/video/robot.openarm}" --out "${RESULTS:-$REPO/real2sim2real/results/openarm_rl_planner.json}"
echo "[rl_planner] done $(date -Is)"
