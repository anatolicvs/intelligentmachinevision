#!/bin/bash
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxgpu
#SBATCH --constraint="A100|L40S|H100|H200"
#SBATCH --job-name=playground_rl
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Train one MuJoCo Playground environment with PPO (rsl_rl) on one GPU.
# The simulation runs on the GPU (MuJoCo Warp). Submit from the repository root.
#
#   sbatch slurms/playground_rl.sh
#   sbatch --export=ALL,ENV_NAME=SO101PickCube slurms/playground_rl.sh
#   sbatch --array=0-4 --export=ALL,ENV_NAME=SO101PickCube slurms/playground_rl.sh
#   sbatch --partition=hpcgwgpu --export=ALL,ENV_NAME=G1WholeBodyTracking slurms/playground_rl.sh
#
# Variables:
#   ENV_NAME    environment id, default CartpoleBalance. The registry has
#               CartpoleBalance, CartpoleSwingUp, CartpoleBalanceVision,
#               SO101PickCube, SO101PickCubeVision, TrossenPickCube,
#               TrossenPickCubeVision, G1WholeBodyTracking.
#   SEED        random seed. Default: the array task id, or 0.
#   OVERRIDES   JSON for the runner, e.g. '{"max_iterations": 2000, "nworld": 2048}'
#   LOG_ROOT    parent of the run directories
#   EXTRA_ARGS  more train.py flags, added last
#
# Install one time on a login node (needs internet), from the repository root:
#   cd third_party/mujoco_playground
#   module load maxwell pixi
#   pixi exec uv sync --extra rl --frozen --managed-python --python 3.12
#
# The constraint keeps the job off V100 nodes: torch 2.11+cu130 has no sm_70
# kernels ("no kernel image is available", login node max-wng032, 2026-11-12).
# Output: $LOG_ROOT/$ENV_NAME/seed$SEED_<job id>/model_<iteration>.pt and
# TensorBoard event files.

set +u

# Under sbatch, $0 is a copy in the Slurm spool directory. Thus use the
# submit directory.
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}" || exit 1
PG=$PWD/third_party/mujoco_playground
[[ -f pixi.toml && -d $PG ]] || {
    echo "[playground] $PWD is not the repository root. Submit from the root." >&2
    exit 2; }
[[ -x $PG/.venv/bin/python ]] || {
    echo "[playground] $PG/.venv is missing. Run the install block in this file." >&2
    exit 2; }

ENV_NAME=${ENV_NAME:-CartpoleBalance}
SEED=${SEED:-${SLURM_ARRAY_TASK_ID:-0}}
OVERRIDES=${OVERRIDES:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
LOG_ROOT=${LOG_ROOT:-/data/dust/user/oezkanay/rslrl_logs}
RUN_DIR=$LOG_ROOT/$ENV_NAME/seed${SEED}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}
read -r -a EXTRA <<< "$EXTRA_ARGS"
OVR=()
[[ -n $OVERRIDES ]] && OVR=(--overrides="$OVERRIDES")

set -u

# The robot models come from mujoco_menagerie. The playground reads the local
# clone third_party/mujoco_menagerie first (_src/paths.py:76), thus a compute
# node needs no internet.
[[ $ENV_NAME == Cartpole* || -d third_party/mujoco_menagerie ]] || {
    echo "[playground] third_party/mujoco_menagerie is missing. Clone it on a login node:" >&2
    echo "[playground]   git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie" >&2
    exit 2; }

export MUJOCO_GL=${MUJOCO_GL:-egl}
# The defaults are in /tmp. Keep the Warp kernel cache on shared storage, so
# each job does not compile the kernels again.
WP_CACHE=${WP_CACHE:-/data/dust/user/oezkanay/.cache/wp_kernel_cache}
mkdir -p "$RUN_DIR" "$WP_CACHE"

"$PG/.venv/bin/python" - <<'PREFLIGHT_PY' || exit 2
import sys, torch
try:
    torch.ones(4, device="cuda").sum().item()
except Exception as exc:
    sys.stderr.write(f"[playground] this node cannot run torch {torch.__version__}: {type(exc).__name__}\n")
    sys.stderr.write(f"[playground] supported: {torch.cuda.get_arch_list()}. Do not use V100 nodes.\n")
    raise SystemExit(1)
print(f"[playground] torch {torch.__version__}  gpu {torch.cuda.get_device_name(0)}")
PREFLIGHT_PY

echo "[playground] env=$ENV_NAME seed=$SEED node=$(hostname) run=$RUN_DIR"
cd "$PG" || exit 1
.venv/bin/python -m mujoco_playground.rl.rsl_rl.train \
    --env="$ENV_NAME" \
    --seed="$SEED" \
    --logdir="$RUN_DIR" \
    --wp_kernel_cache_dir="$WP_CACHE" \
    "${OVR[@]}" \
    "${EXTRA[@]}"
STATUS=$?
ls "$RUN_DIR"/model_*.pt >/dev/null 2>&1 || {
    echo "[playground] no checkpoint in $RUN_DIR (exit $STATUS)" >&2
    exit 1; }
exit $STATUS
