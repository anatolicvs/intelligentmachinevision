#!/usr/bin/env bash
# Run the Python of the cuVSLAM container with the GPU, from the repository root: integrations/cuvslam/py.sh -m MODULE ...
set -euo pipefail
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=$IMV_DATA/cuvslam
LIBS=$(printf '%s:' "$ROOT"/venv/lib/python3.12/site-packages/nvidia/*/lib)
if [[ ${1:-} == --libs ]]; then echo "${LIBS%:}"; exit 0; fi
# The value holds commas, which --env would split: the SINGULARITYENV_ prefix passes it whole.
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then export SINGULARITYENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; fi
exec singularity exec --nv --cleanenv --env PYTHONPATH="$PWD",PYTHONNOUSERSITE=1,LD_LIBRARY_PATH="${LIBS%:}" -B "$IMV_DATA" -B "$PWD" --pwd "$PWD" \
  "$ROOT/python.sif" "$ROOT/venv/bin/python" "$@"
