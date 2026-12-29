#!/usr/bin/env bash
# The command line of the ROS 2 on Kubernetes lab. Runs k8slab in the pixi environment `ros`.
#
#   bash integrations/ros_k8s/lab.sh doctor          # what does this machine allow?
#   bash integrations/ros_k8s/lab.sh up              # start the cluster, keep it until Ctrl-C
#   bash integrations/ros_k8s/lab.sh kubectl get nodes -o wide
#   bash integrations/ros_k8s/lab.sh run list        # the experiments
#   bash integrations/ros_k8s/lab.sh test            # all tests
#
# No root, no Docker, no port on the host: the cluster lives in private Linux namespaces and ends with this script.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$repo"
export ROS_K8S_HOME=${ROS_K8S_HOME:-$IMV_DATA/ros_k8s}
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
# `kubectl` gets its paths and file names from the folder where you are; the lab runs in the tutorial folder.
exec pixi run --quiet --frozen -e ros env --chdir="$here" python -m k8slab "$@"
