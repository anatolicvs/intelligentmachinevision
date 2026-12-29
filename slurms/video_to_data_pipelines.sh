#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
#SBATCH --job-name=v2d_pipelines
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Pipelines on top of the Video to Data lesson (integrations/video_to_data/README.md, "Use it in the robot
# pipelines"). CPU only. Submit from the repository root:
#
#   sbatch slurms/video_to_data_pipelines.sh
#
# Stage: residual_ppo  PPO learns a residual on the retargeted motion with each reward variant and seed
#        (integrations/video_to_data/pipelines/residual_ppo.py); one worker process for each run.
#
# Variables:
#   PY          Python with torch (CPU) and MuJoCo. Default $IMV_DATA/video_to_data/pipelines/venv/bin/python
#               (packages: integrations/video_to_data/pipelines/requirements.lock.txt)
#   SEEDS       seeds for each variant. Default 24: 4 variants x 24 seeds = one run on each of 96 cores
#   ITERATIONS  PPO iterations of 8 episodes each. Default 1200 (96 runs on 96 CPU threads took 1 h 47 min)
# Outputs: integrations/video_to_data/results/residual_ppo_<ITERATIONS>it.json, $IMV_DATA/video_to_data/runs/<job id>/.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${PY:-$IMV_DATA/video_to_data/pipelines/venv/bin/python}
SEEDS=${SEEDS:-24}
ITERATIONS=${ITERATIONS:-1200}
JOB=${SLURM_JOB_ID:-local}
OUT=$IMV_DATA/video_to_data/runs/$JOB
mkdir -p "$OUT" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MUJOCO_GL=egl
NCPU=$(nproc)
echo "[v2d_pipelines] job $JOB, $NCPU cores, seeds $SEEDS, iterations $ITERATIONS"
T0=$(date +%s)
env -u PYTHONPATH PYTHONPATH="$REPO" "$PY" -m integrations.video_to_data.pipelines.residual_ppo \
  --out "$OUT/residual_ppo.json" --seeds "$SEEDS" --iterations "$ITERATIONS" --workers "$NCPU"
RC=$?
[[ $RC -eq 0 ]] && cp "$OUT/residual_ppo.json" "integrations/video_to_data/results/residual_ppo_${ITERATIONS}it.json"
echo "[v2d_pipelines] exit $RC after $(( $(date +%s) - T0 )) s"
exit $RC
