#!/usr/bin/env bash
# How long does one answer take? Three forms of the network, 100 and 10 passes, without Kubernetes.
#
#   bash integrations/gpu_serving_k8s/engines.sh            # writes engines.json into $RESULTS
#
# The forms run one after the other on one GPU, so that none of them slows down another one.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
results=${RESULTS:-${GPU_SERVING_HOME:-$IMV_DATA/gpu_serving_k8s}/runs}
rows=()
for engine in pytorch pytorch16 tensorrt; do
  for passes in 100 10; do
    row=$(bash "$here/box.sh" python bench.py /models/v1 --engine "$engine" --passes "$passes" | tail -n 1)
    echo "$row"
    rows+=("$row")
  done
done
printf '%s\n' "${rows[@]}" | python3 -c 'import json, sys; print(json.dumps([json.loads(line) for line in sys.stdin], indent=1))' > "$results/engines.json"
