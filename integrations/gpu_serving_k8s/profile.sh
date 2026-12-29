#!/usr/bin/env bash
# Record one server with NVIDIA Nsight Systems: how long does the GPU compute, and what does it compute?
#
#   bash integrations/gpu_serving_k8s/profile.sh pytorch          # or tensorrt
#
# The recordings go to $GPU_SERVING_HOME/runs/profile. Open a .nsys-rep file with the program Nsight Systems.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
home=${GPU_SERVING_HOME:-$IMV_DATA/gpu_serving_k8s} engine=$1
results=${RESULTS:-$home/runs}
mkdir -p "$home/runs/profile" "$results"
for nsys in $(ls -d /opt/nvidia/nsight-systems/*/bin/nsys | sort -Vr); do      # some versions crash with some PyTorch versions
  bash "$here/box.sh" "$nsys" profile --trace=cuda,nvtx --export=sqlite --force-overwrite=true -o "/runs/profile/$engine" \
    python bench.py /models/v1 --engine "$engine" --robots 1 --repeats 5 > "$home/runs/profile/$engine.log" 2>&1 && break
done
python3 "$here/../../real2sim2real/tools/nsight.py" "$home/runs/profile/$engine.sqlite" --range answer > "$results/profile-$engine.json"
