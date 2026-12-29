#!/bin/bash
#SBATCH --time=0-00:30:00
#SBATCH --nodes=1
#SBATCH --job-name=turtlebot3_lime
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#
# TurtleBot3 Lime lesson (integrations/turtlebot3_lime/README.md): the tests, the static checks of the
# upstream project, the nine experiments, and the ROS 2 bridge. All of it runs on the CPU. The GPU only
# renders the camera images of MuJoCo (MUJOCO_GL=egl). Submit from the repository root:
#
#   sbatch slurms/turtlebot3_lime.sh
#   sbatch --export=ALL,ROS=0 slurms/turtlebot3_lime.sh    # without the ROS 2 part
#
# Variables:
#   ROS  0 skips the two steps that need the pixi environment ros. Default 1.
# The experiments write integrations/turtlebot3_lime/results/ and figures/: the record of the lesson.
# Needs: the pixi environment pora, and the submodule third_party/turtlebot3-lime-isaac-sim for the
# checks against the upstream files (the other steps run without it).

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO"
export MUJOCO_GL=egl PYTHONNOUSERSITE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN="pixi run --frozen -e pora python"

echo "[turtlebot3_lime] tests"
$RUN -m pytest -q -p no:cacheprovider integrations/turtlebot3_lime

echo "[turtlebot3_lime] static checks of the upstream project"
$RUN -m integrations.turtlebot3_lime.upstream_check | tail -n 1

echo "[turtlebot3_lime] experiments"
$RUN -m integrations.turtlebot3_lime.experiments

if [[ ${ROS:-1} == 1 ]]; then
  export ROS_LOG_DIR=${ROS_LOG_DIR:-${IMV_LOGS:-logs}/ros}
  mkdir -p "$ROS_LOG_DIR"
  echo "[turtlebot3_lime] checks with ROS 2 programs"
  pixi run --frozen -e ros python -m integrations.turtlebot3_lime.upstream_check --ros | tail -n 4
  echo "[turtlebot3_lime] ROS 2 bridge"
  pixi run --frozen -e ros python -m integrations.turtlebot3_lime.ros_smoke
fi
echo "[turtlebot3_lime] done"
