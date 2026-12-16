#!/usr/bin/env bash
# Run one step of the edge part (ours) with the edge environment of install_env.sh.
#
#   bash integrations/policy_api/edge/run.sh export
#   CUDA_VISIBLE_DEVICES=1 bash integrations/policy_api/edge/run.sh bench latency
#
# The first argument names a module of integrations/policy_api/edge; the rest goes to it.
# Settings: POLICY_API_ROOT (default $IMV_DATA/policy_api), POLICY_API_EDGE_DIR (default $POLICY_API_ROOT/edge).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
# shellcheck source=/dev/null
source "$repo/tools/env.sh"
root=${POLICY_API_ROOT:-$IMV_DATA/policy_api}
py=$root/edge_venv/bin/python
[[ -x $py ]] || { echo "missing $py: run integrations/policy_api/edge/install_env.sh" >&2; exit 2; }
if [[ -z ${IMV_NODE_ALIAS:-} ]]; then
  # A results file holds a pseudonym of the computer, never its name.
  IMV_NODE_ALIAS=$(pixi run --frozen -e pora python "$repo/tools/public_export.py" pseudonym "$(hostname -s)" \
                   2>/dev/null | awk 'END {print $NF}') || true
fi
mod=$1
shift
cd "$repo"
exec env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH="$repo" POLICY_API_ROOT="$root" \
  IMV_NODE_ALIAS="${IMV_NODE_ALIAS:-not recorded}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  HF_HUB_DISABLE_TELEMETRY=1 USE_HUB_KERNELS=0 MPLBACKEND=Agg OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}" \
  TMPDIR="${EDGE_TMPDIR:-$root/tmp_build}" \
  "$py" -m "integrations.policy_api.edge.$mod" "$@"
