#!/bin/bash
# Local proof of the Kaggle notebook: run it twice with jupyter nbconvert, as the user and with USER=root
# (Kaggle runs notebooks as root), then write proof/proof.json. Run from the repository root:
#
#   integrations/drone_mujoco/rl/kaggle/proof_local.sh OUT_DIR
#
# Variables: POLICY_DIR (default $IMV_DATA/hf_staging/x2-gate-ppo): the staged policy files. The notebook reads
# them through X2_POLICY_DIR instead of the Hub, and checks each SHA-256 against reference/policy.json.
set -uo pipefail
REPO=$(git rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
OUT=${1:?usage: proof_local.sh OUT_DIR}
POLICY_DIR=${POLICY_DIR:-$IMV_DATA/hf_staging/x2-gate-ppo}
NB=$REPO/integrations/drone_mujoco/rl/kaggle/notebooks/x2-gate-ppo-evaluate.ipynb
JUPYTER=$REPO/.pixi/envs/pora/bin/jupyter
runs=()
for who in user root; do
  dir=$OUT/$who
  mkdir -p "$dir" && cp "$NB" "$dir/" || exit 1
  t0=$(date +%s)
  if [[ $who == root ]]; then extra=(USER=root LOGNAME=root); else extra=(); fi
  (cd "$dir" && env -u PYTHONPATH "${extra[@]}" PYTHONNOUSERSITE=1 X2_POLICY_DIR="$POLICY_DIR" \
    "$JUPYTER" nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3600 \
    x2-gate-ppo-evaluate.ipynb --output run.ipynb > nbconvert.log 2>&1)
  status=$?
  printf '{"name": "local_%s", "env_user": "%s", "wall_s": %d, "exit": %d}\n' "$who" "${extra[0]:-USER=$USER}" \
    $(($(date +%s) - t0)) $status | sed "s/USER=$USER/USER=(account)/" > "$dir/run_meta.json"
  echo "[proof] $who: exit $status, $(cat "$dir/run_meta.json")"
  ((status == 0)) && runs+=("$dir")
done
PYTHONNOUSERSITE=1 "$REPO/.pixi/envs/pora/bin/python" "$REPO/integrations/drone_mujoco/rl/kaggle/build_kaggle.py" \
  --collect "${runs[@]}"
