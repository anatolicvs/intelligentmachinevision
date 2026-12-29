#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --job-name=r2s_openarm_cpu
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# CPU part of the OpenArm lesson (real2sim2real/openarm/README.md): the truth scene and the pick benchmark.
#
#   sbatch real2sim2real/slurms/r2s_openarm_cpu.sh
#   sbatch --export=ALL,STAGES="bench",SCENE=$IMV_DATA/real2sim2real/runs/openarm_JOB/scenes/NAME real2sim2real/slurms/r2s_openarm_cpu.sh
#
# Stages: truth (synthetic tabletop with exact assets, then OpenArm),
# bench (50 picks at each of five finger frictions).
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=$IMV_DATA/real2sim2real/envs/core/bin/python
export MUJOCO_GL=egl PYTHONPATH=$REPO
STAGES=${STAGES:-"truth bench"}
SCENE=${SCENE:-$IMV_DATA/real2sim2real/scenes/openarm_truth}
for stage in $STAGES; do
  echo "[r2s_openarm_cpu] stage $stage $(date -Is)"
  case $stage in
    truth) "$PY" -m real2sim2real.openarm.run --truth-scene --scene "$SCENE" ;;
    bench) "$PY" -m real2sim2real.openarm.benchmark --scene "$SCENE" --episodes "${EPISODES:-50}" \
        --workers "${SLURM_CPUS_PER_TASK:-8}" ${OUT:+--out "$OUT"} ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo "[r2s_openarm_cpu] done $(date -Is)"
