#!/usr/bin/env bash
# Serve a robot policy on all GPUs of this machine with Kubernetes. README.md explains each command.
#
#   bash integrations/gpu_serving_k8s/serve.sh smoke     # start, ask the policy, stop
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export GPU_SERVING_HOME=${GPU_SERVING_HOME:-$IMV_DATA/gpu_serving_k8s}
export ROS_K8S_HOME=${ROS_K8S_HOME:-$IMV_DATA/ros_k8s} PIPELINE_K8S_HOME=${PIPELINE_K8S_HOME:-$IMV_DATA/k8s_demo}
export PYTHONPATH="$here:$repo/integrations/ros_k8s" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd "$repo"
[[ ${1:-} == test ]] && exec pixi run --quiet --frozen -e ros python -m pytest -q -p no:cacheprovider "$here/tests"
# `k8slab python FILE` makes private Linux namespaces and runs the file inside them. The cluster ends with the file.
exec pixi run --quiet --frozen -e ros python -m k8slab python "$here/experiments.py" "$@"
