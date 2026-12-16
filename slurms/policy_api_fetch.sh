#!/bin/bash
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
#SBATCH --job-name=policy_api_fetch
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Policy API project: download the two videos and the pinned models. CPU only, needs internet.
# Guide: integrations/policy_api/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/policy_api_fetch.sh
#   tools/submit.sh --export=ALL,MODELS="student florence" slurms/policy_api_fetch.sh
#
# Variables:
#   MODELS           model keys of integrations/policy_api/pins.py. Default "student florence teacher".
#                    The teacher has 406 GB.
#   POLICY_API_ROOT  data folder. Default $IMV_DATA/policy_api.
#   HF_TOKEN         optional; none of the models needs it. The script reads ~/.config/hf/token.env if it exists.
#
# Needs: the environment of integrations/policy_api/install_env.sh.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
ROOT=${POLICY_API_ROOT:-$IMV_DATA/policy_api}
MODELS=${MODELS:-"student florence teacher"}
PY=$ROOT/venv/bin/python
[[ -x $PY ]] || { echo "missing $PY: run integrations/policy_api/install_env.sh" >&2; exit 1; }
if [[ -f $HOME/.config/hf/token.env ]]; then set -a; source "$HOME/.config/hf/token.env"; set +a; fi
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=$ROOT/hf_home
unset PYTHONPATH
export PYTHONPATH=$REPO

echo "[policy_api_fetch] job ${SLURM_JOB_ID:-manual} models: $MODELS"
"$PY" -m integrations.policy_api.fetch videos || exit 1
# shellcheck disable=SC2086  # the model keys are separate words
"$PY" -m integrations.policy_api.fetch models $MODELS || exit 1
du -sh "$ROOT"/models/* "$ROOT"/videos
echo "[policy_api_fetch] done"
