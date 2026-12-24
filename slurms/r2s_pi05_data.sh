#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --job-name=r2s_pi05_data
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# CPU part of slurms/r2s_pi05.sh: demonstrations, LeRobot dataset, normalization statistics. Then the GPU job:
#
#   jid=$(tools/submit.sh --parsable slurms/r2s_pi05_data.sh | tail -1)
#   tools/submit.sh --dependency=afterok:$jid --export=ALL,STAGES="train eval droid" slurms/r2s_pi05.sh
#   tools/submit.sh --time=02:00:00 --export=ALL,N_DEMOS=20,STEPS=200,SEEDS=0,EVAL_SEEDS="1000 1010",TAG=pilot slurms/r2s_pi05.sh
#
# Install once: bash real2sim2real/envs/core.sh; the openpi environment of slurms/openpi_finetune.sh with the
# pi05_base and pi05_droid checkpoints (vla/tools/openpi_fetch_checkpoint.py); tensorboardX in that environment.
#
# Stages (STAGES): demos (scripted expert, CPU pool), convert (LeRobot dataset), stats (normalization),
# train (one seed per GPU), eval (one policy server per GPU, rollouts on held-out seeds), droid (zero-shot pi05_droid).
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
STAGES=${STAGES:-"demos convert stats"}
SCENE=${SCENE:-$IMV_DATA/real2sim2real/scenes/tabletop_truth}
N_DEMOS=${N_DEMOS:-300}
DEMO_SEED=${DEMO_SEED:-0}
export REPO_ID=${REPO_ID:-r2s/tidybot_tabletop}
ROBOT=${ROBOT:-tidybot}  # tidybot or g1
DEMOS=${DEMOS:-demos.${ROBOT}_expert}  # demos.tidybot_relook: physics once, four looks (real2sim2real/r2s2r/README.md)
CONFIG=${CONFIG:-pi05_r2s_${ROBOT}_lora}
MAX_TICKS=${MAX_TICKS:-$([[ $ROBOT == g1 ]] && echo 500 || echo 300)}
SEEDS=${SEEDS:-"0 1 2 3"}
STEPS=${STEPS:-10000}
EVAL_SEEDS=${EVAL_SEEDS:-"1000 1100"}
TAG=${TAG:-main}
export OPENPI_ROOT=${OPENPI_ROOT:-$IMV_DATA/openpi}
OPY=$OPENPI_ROOT/venv/bin/python
CPY=$IMV_DATA/real2sim2real/envs/core/bin/python
export PYTHONPATH=$REPO MUJOCO_GL=egl TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export HF_HOME=$OPENPI_ROOT/hf_home HF_LEROBOT_HOME=$OPENPI_ROOT/hf_home/lerobot OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data
export XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
OUT=$REPO/real2sim2real/results
NGPU=0
R=$IMV_DATA/real2sim2real/runs/pi05_${SLURM_JOB_ID:-local}
mkdir -p "$R" "$OUT"
ckpt() { ls -d "$OPENPI_ROOT/r2s/checkpoints/$CONFIG/$1"/[0-9]* 2>/dev/null | sort -t/ -k1 -V | tail -1; }
wait_port() { for _ in $(seq 1 600); do (echo > /dev/tcp/127.0.0.1/$1) 2>/dev/null && return 0; sleep 2; done; return 1; }
for stage in $STAGES; do
  echo "[r2s_pi05] stage $stage $(date -Is)"
  case $stage in
    demos) "$CPY" -c "from real2sim2real.core import dispatch; from real2sim2real.core.bundle import SceneBundle
print(dispatch.run(SceneBundle('$SCENE'), '$DEMOS', {'n_episodes': $N_DEMOS, 'seed': $DEMO_SEED, 'workers': 60}))" || exit 1 ;;
    convert) "$OPY" -m real2sim2real.policy.to_lerobot --episodes "$SCENE/demos/$DEMOS" --repo-id "$REPO_ID" --robot-type "$ROBOT" \
        --writer-processes 24 --writer-threads 2 || exit 1 ;;
    stats) JAX_PLATFORMS=cpu "$OPY" -m real2sim2real.policy.openpi_r2s stats --config "$CONFIG" || exit 1 ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo "[r2s_pi05] done $(date -Is)"
