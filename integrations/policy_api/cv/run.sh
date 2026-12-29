#!/usr/bin/env bash
# Run one command of integrations/policy_api/cv (ours) with the policy API venv and the cv overlay.
#
#   bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.calib sweep
#   bash integrations/policy_api/cv/run.sh -m pytest -q integrations/policy_api/cv/tests
#
# Arguments go to python. The working directory becomes the repository root, so `-m` module paths work.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
root=${POLICY_API_ROOT:-$IMV_DATA/policy_api}
cd "$repo"
exec env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH="$repo:$root/cv_overlay" POLICY_API_ROOT="$root" \
    TORCH_HOME="$root/cv/torch_home" MPLBACKEND=Agg OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" \
    "$root/venv/bin/python" "$@"
