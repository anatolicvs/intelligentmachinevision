#!/usr/bin/env bash
# Run one command inside the image of the policy, on one GPU, without Kubernetes.
#
#   bash integrations/gpu_serving_k8s/box.sh python bench.py /models/v1 --robots 1 32
#
# GPU=2 picks another GPU (default 0). $GPU_SERVING_HOME/models is /models, $GPU_SERVING_HOME/runs is /runs.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export GPU_SERVING_HOME=${GPU_SERVING_HOME:-$IMV_DATA/gpu_serving_k8s}
# shellcheck source=/dev/null
source "$here/podman.sh"
pod image exists localhost/policy:1 || pod load --quiet -i "$GPU_SERVING_HOME/policy.tar" > /dev/null
mkdir -p "$GPU_SERVING_HOME/runs"
PYTHONDONTWRITEBYTECODE=1 pixi run --quiet --frozen -e ros python "$here/gpu_cluster.py" > "$store/cdi/nvidia.yaml"      # the list of the GPUs
nsight=(); [[ -d /opt/nvidia/nsight-systems ]] && nsight=(-v /opt/nvidia/nsight-systems:/opt/nvidia/nsight-systems:ro)
pod run --rm --network none --device "nvidia.com/gpu=${GPU:-0}" \
  -v "$here:/app:ro" -v "$GPU_SERVING_HOME/models:/models" -v "$GPU_SERVING_HOME/runs:/runs" "${nsight[@]}" localhost/policy:1 "$@"
