#!/bin/bash
#SBATCH --time=0-00:20:00
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=pipeline_array
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#
# The benchmark of integrations/pipeline_k8s as a plain Slurm array: same image, same program, no Kubernetes.
# SLURM_ARRAY_TASK_ID takes the place of JOB_COMPLETION_INDEX. Submit from the repository root:
#
#   sbatch slurms/pipeline_array.sh
#
# Then join the shards:  bash integrations/pipeline_k8s/merge_array.sh ARRAY_JOB_ID
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
home=${PIPELINE_K8S_HOME:-$IMV_DATA/k8s_demo}
scene=${SCENE_DIR:-$IMV_DATA/real2sim2real/openarm_release/truth/robot.openarm}
out=$home/runs/array_$SLURM_ARRAY_JOB_ID
mkdir -p "$out"
"$(command -v apptainer || command -v singularity)" run --bind "$scene:/scene:ro" --bind "$out:/results" \
  "$home/r2s-bench.sif" run --shards "$SLURM_ARRAY_TASK_COUNT" --episodes 50
