#!/bin/bash
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=mjlab_rl
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Train a legged-locomotion policy with mjlab-agility (Agility Digit V3,
# MuJoCo Warp, PPO via rsl_rl). The job writes .pt checkpoints and an ONNX
# file of the policy. Submit from the repository root.
#
#   tools/submit.sh slurms/mjlab_rl.sh
#   tools/submit.sh --export=ALL,TASK=Mjlab-Velocity-Rough-Digit-V3 slurms/mjlab_rl.sh
#   tools/submit.sh --export=ALL,NUM_ENVS=256,MAX_ITERATIONS=20 slurms/mjlab_rl.sh
#
# Variables:
#   TASK            Mjlab-Velocity-Flat-Digit-V3 (default),
#                   Mjlab-Velocity-Flat-Digit-V3-Load, Mjlab-Velocity-Rough-Digit-V3
#   NUM_ENVS        parallel worlds, default 2048 (the README value)
#   MAX_ITERATIONS  PPO iterations, default 12000 (the README value)
#   SEED            random seed, default: the array task id, or 42
#   LOG_ROOT        working directory of the run. Default $HOME/mjlab_runs. The trainer
#                   writes logs/rsl_rl/<experiment>/<timestamp>/ below it.
#   EXTRA_ARGS      more train options, added last
#
# Install one time on a login node (needs internet), from the repository root. The mjlab-agility lock file
# names a MuJoCo development build that py.mujoco.org no longer serves
# (HTTP 404), and newer MuJoCo builds break the pinned mujoco_warp revision
# (mjENBL_MULTICCD is gone). Thus sync without the lock, then pin the releases:
#   source tools/env.sh                    # pixi from your site file
#   cd third_party/mjlab-agility
#   pixi exec uv sync --extra cu128 --upgrade-package mujoco --managed-python --python 3.12
#   git checkout uv.lock
#   pixi exec uv pip install --python .venv/bin/python mujoco==3.5.0 warp-lang==1.12.0 --index-url https://pypi.org/simple

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"
MJ=$PWD/third_party/mjlab-agility
[[ -x $MJ/.venv/bin/train ]] || {
    echo "[mjlab] $MJ/.venv is missing. Run the install block in this file." >&2
    exit 2; }

TASK=${TASK:-Mjlab-Velocity-Flat-Digit-V3}
NUM_ENVS=${NUM_ENVS:-2048}
MAX_ITERATIONS=${MAX_ITERATIONS:-12000}
SEED=${SEED:-${SLURM_ARRAY_TASK_ID:-42}}
EXTRA_ARGS=${EXTRA_ARGS:-}
LOG_ROOT=${LOG_ROOT:-$HOME/mjlab_runs}
read -r -a EXTRA <<< "$EXTRA_ARGS"

set -u

export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYTHONDONTWRITEBYTECODE=1          # keep the submodule clean
export WANDB_MODE=disabled                # the default logger is wandb; it asks for a login
mkdir -p "$LOG_ROOT"

"$MJ/.venv/bin/python" - <<'PREFLIGHT_PY' || exit 2
import sys, torch
try:
    torch.ones(4, device="cuda").sum().item()
except Exception as exc:
    sys.stderr.write(f"[mjlab] this node cannot run torch {torch.__version__}: {type(exc).__name__}\n")
    raise SystemExit(1)
print(f"[mjlab] torch {torch.__version__}  gpu {torch.cuda.get_device_name(0)}")
PREFLIGHT_PY

echo "[mjlab] task=$TASK envs=$NUM_ENVS iterations=$MAX_ITERATIONS seed=$SEED node=$(hostname) logs=$LOG_ROOT/logs/rsl_rl"
cd "$LOG_ROOT" || exit 1
"$MJ/.venv/bin/train" "$TASK" \
    --env.scene.num-envs "$NUM_ENVS" \
    --agent.max-iterations "$MAX_ITERATIONS" \
    --agent.seed "$SEED" \
    --agent.logger tensorboard \
    "${EXTRA[@]}"
STATUS=$?
NEWEST=$(ls -dt "$LOG_ROOT"/logs/rsl_rl/*/* 2>/dev/null | head -1)
ls "$NEWEST"/model_*.pt >/dev/null 2>&1 || {
    echo "[mjlab] no checkpoint in '$NEWEST' (exit $STATUS)" >&2
    exit 1; }
echo "[mjlab] run directory: $NEWEST"; ls "$NEWEST" | head -20
exit $STATUS
