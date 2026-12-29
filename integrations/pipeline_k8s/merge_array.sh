#!/usr/bin/env bash
# Join the shards of slurms/pipeline_array.sh and compare them with the result file in git.
#
#   bash integrations/pipeline_k8s/merge_array.sh ARRAY_JOB_ID     # writes results/slurm_array.json
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
home=${PIPELINE_K8S_HOME:-$IMV_DATA/k8s_demo}
out=$home/runs/array_$1
shards=$(find "$out" -name 'shard_*.json' | wc -l)
"$(command -v apptainer || command -v singularity)" run --bind "$out:/results" --bind "$repo/real2sim2real/results:/reference:ro" \
  "$home/r2s-bench.sif" merge --shards "$shards" --episodes 50 --reference /reference/openarm_benchmark_openarm_truth.json
python3 - "$out/merged.json" "$here/results/slurm_array.json" "$1" "$shards" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
value = {"slurm_array_job": int(sys.argv[3]), "shards": int(sys.argv[4]),
         **{k: m[k] for k in ("table", "work_seconds", "against_reference")}}
open(sys.argv[2], "w").write(json.dumps(value, indent=1) + "\n")
PY
