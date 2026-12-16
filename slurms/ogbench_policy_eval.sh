#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --job-name=ogbench_policy_eval
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Evaluates the model folders of two lessons on one CPU node, as a user of the Hugging Face Hub does it:
# each policy plays EPISODES episodes in MuJoCo through the file ogbench_policy.py of the folder itself.
#   reinforcement_learning/offline_actor_critic/hub.py export   -> STAGING/ogbench-offline-actor-critic
#   reinforcement_learning/offline_to_online/hub.py export      -> STAGING/ogbench-offline-to-online
# From the repository root:
#
#   tools/submit.sh slurms/ogbench_policy_eval.sh
#   tools/submit.sh --export=ALL,POLICIES="cube-double/qcfql",REPOS=ogbench-offline-to-online slurms/ogbench_policy_eval.sh
#
# Variables:
#   STAGING   folder with the model folders. Default $IMV_DATA/hf_staging
#   REPOS     model folders. Default "ogbench-offline-actor-critic ogbench-offline-to-online"
#   POLICIES  name prefixes of policies. Default: all
#   EPISODES  episodes for each policy. Default 50
#   OUT       results folder. Default $IMV_DATA/ogbench_policy_eval/<job id>: REPO.json and node.txt
#   PY        Python with torch, safetensors and ogbench. Default $IMV_DATA/offline_to_online/venv/bin/python

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
STAGING=${STAGING:-$IMV_DATA/hf_staging}
OUT=${OUT:-$IMV_DATA/ogbench_policy_eval/${SLURM_JOB_ID:-local}}
PY=${PY:-$IMV_DATA/offline_to_online/venv/bin/python}
export PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable
mkdir -p "$OUT" || exit 1
CORES=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
{ lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1; echo "$CORES cores"; } | tee "$OUT/node.txt"
CODE=0
for R in ${REPOS:-ogbench-offline-actor-critic ogbench-offline-to-online}; do
    T0=$(date +%s)
    "$PY" "$STAGING/$R/ogbench_policy.py" verify --source "$STAGING/$R" || CODE=1
    # shellcheck disable=SC2086  # POLICIES is a list of words
    "$PY" "$STAGING/$R/ogbench_policy.py" evaluate --source "$STAGING/$R" ${POLICIES:+--policy $POLICIES} \
        --episodes "${EPISODES:-50}" --workers "$CORES" --out "$OUT/$R.json" || CODE=1
    echo "[eval] $R: $(($(date +%s) - T0)) s"
done
exit $CODE
