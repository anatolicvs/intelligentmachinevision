#!/usr/bin/env bash
# Run the robot benchmark on a real Kubernetes cluster without root, or as a Slurm-style loop with the same image.
#
#   bash integrations/pipeline_k8s/demo.sh doctor        # does this machine allow it?
#   bash integrations/pipeline_k8s/demo.sh smoke         # start the cluster, run 2 shards, show the nodes and pods
#   bash integrations/pipeline_k8s/demo.sh all           # every experiment, writes results/*.json
#   bash integrations/pipeline_k8s/demo.sh test          # unit tests and the cluster test
#
# The cluster lives in private Linux namespaces and ends with this script.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export ROS_K8S_HOME=${ROS_K8S_HOME:-$IMV_DATA/ros_k8s} PIPELINE_K8S_HOME=${PIPELINE_K8S_HOME:-$IMV_DATA/k8s_demo}
export SCENE_DIR=${SCENE_DIR:-$IMV_DATA/real2sim2real/openarm_release/truth/robot.openarm}
export PYTHONPATH="$here:$repo/integrations/ros_k8s" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PIPELINE_K8S_HOST=$(uname -n | cut -d. -f1)
cd "$repo"
if [[ ${1:-} == test ]]; then
  pixi run --quiet --frozen -e ros python -m pytest -q -p no:cacheprovider "$here/tests" "${@:2}"
  set -- smoke
fi
# `python FILE` of k8slab makes the namespaces and runs the file inside them.
exec pixi run --quiet --frozen -e ros python -m k8slab python "$here/experiments.py" "$@"
