#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# GPU: one policy server per GPU, rollouts on the same GPU
#SBATCH --job-name=r2s_looks_eval
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Success of trained pi0.5 policies under three looks: as built, training looks, held-out looks
# (real2sim2real/r2s2r/README.md). From the repository root:
#
#   sbatch --export=ALL,TAG=main,REPO_ID=r2s/tidybot_tabletop_r2s real2sim2real/slurms/r2s_looks_eval.sh
#   sbatch --export=ALL,TAG=relook,REPO_ID=r2s/tidybot_tabletop_relook real2sim2real/slurms/r2s_looks_eval.sh
#
# The policies come from real2sim2real/slurms/r2s_pi05.sh with the same TAG. REPO_ID names the dataset of the training: the
# normalization statistics in the checkpoint carry that name.
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
SCENE=${SCENE:-$IMV_DATA/real2sim2real/scenes/tabletop_r2s}
TAG=${TAG:-main}
export REPO_ID=${REPO_ID:-r2s/tidybot_tabletop_r2s}
CONFIG=${CONFIG:-pi05_r2s_tidybot_lora}
SEEDS=${SEEDS:-"0 1 2 3"}
EVAL_SEEDS=${EVAL_SEEDS:-"1000 1100"}
LOOKS=${LOOKS:-"clean train ood"}
STEP=${STEP:-9999}
export OPENPI_ROOT=${OPENPI_ROOT:-$IMV_DATA/openpi}
OPY=$OPENPI_ROOT/venv/bin/python
CPY=$IMV_DATA/real2sim2real/envs/core/bin/python
export PYTHONPATH=$REPO MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HOME=$OPENPI_ROOT/hf_home HF_LEROBOT_HOME=$OPENPI_ROOT/hf_home/lerobot OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data
export XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
OUT=${OUT:-$REPO/real2sim2real/results}
NGPU=$(nvidia-smi -L | wc -l)
R=$IMV_DATA/real2sim2real/runs/looks_${TAG}_${SLURM_JOB_ID:-local}
mkdir -p "$R" "$OUT"
SERVERS=()
trap 'kill "${SERVERS[@]}" 2>/dev/null || true' EXIT
one() {  # seed, gpu
  local s=$1 port=$((8200 + $1)) c=$OPENPI_ROOT/r2s/checkpoints/$CONFIG/${TAG}_seed$1/$STEP
  python3 -m real2sim2real.tools.weights "$c" > /dev/null || { echo "[looks] FAILED seed $s: no checkpoint of step $STEP" >&2; return 1; }
  for _ in $(seq 1 300); do (echo > /dev/tcp/127.0.0.1/$port) 2>/dev/null && break; sleep 2; done
  CUDA_VISIBLE_DEVICES=$2 "$CPY" -m real2sim2real.r2s2r.look_eval --robot-dir "$SCENE/robot/robot.tidybot" --port $port \
    --looks $LOOKS --seeds $EVAL_SEEDS --label "${CONFIG}_${TAG}_seed$s step $STEP" \
    --out "$OUT/r2s2r_pi05_${TAG}_seed$s.json" > "$R/eval_seed$s.log" 2>&1 \
    || { echo "[looks] FAILED seed $s" >&2; tail -20 "$R/eval_seed$s.log" "$R/serve_seed$s.log" >&2; return 1; }
  tail -1 "$R/eval_seed$s.log"
}
i=0
for s in $SEEDS; do
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) "$OPY" -m real2sim2real.policy.openpi_r2s serve --config "$CONFIG" \
    --checkpoint "$OPENPI_ROOT/r2s/checkpoints/$CONFIG/${TAG}_seed$s/$STEP" --port $((8200 + s)) > "$R/serve_seed$s.log" 2>&1 &
  SERVERS+=($!); i=$((i + 1))
done
i=0; PIDS=(); rc=0
for s in $SEEDS; do one "$s" $((i % NGPU)) & PIDS+=($!); i=$((i + 1)); done
for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
echo "[looks] done $(date -Is) rc $rc"
exit $rc
