#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --job-name=r2s_openarm_cpu
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# CPU part of the OpenArm lesson (real2sim2real/openarm/README.md): tests, the truth scene and the pick benchmark.
#
#   tools/submit.sh slurms/r2s_openarm_cpu.sh
#   tools/submit.sh --export=ALL,STAGES="bench",SCENE=$IMV_DATA/real2sim2real/runs/openarm_JOB/scenes/NAME slurms/r2s_openarm_cpu.sh
#
# Stages: tests (pytest of the OpenArm tests), truth (synthetic tabletop with exact assets, then OpenArm),
# bench (50 picks at three finger frictions, all cores).
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
source tools/env.sh
PY=$IMV_DATA/real2sim2real/envs/core/bin/python
export MUJOCO_GL=egl PYTHONPATH=$REPO
STAGES=${STAGES:-"tests truth bench"}
SCENE=${SCENE:-$IMV_DATA/real2sim2real/scenes/openarm_truth}
for stage in $STAGES; do
  echo "[r2s_openarm_cpu] stage $stage $(date -Is)"
  case $stage in
    tests) "$PY" -m pytest real2sim2real/tests/test_openarm.py -q -p no:cacheprovider ;;
    truth) "$PY" -m real2sim2real.openarm.run --truth-scene --scene "$SCENE" ;;
    bench) "$PY" -m real2sim2real.openarm.benchmark --scene "$SCENE" --episodes "${EPISODES:-50}" \
        --workers "${SLURM_CPUS_PER_TASK:-8}" ${OUT:+--out "$OUT"} ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo "[r2s_openarm_cpu] done $(date -Is)"
