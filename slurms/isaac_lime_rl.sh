#!/bin/bash
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=isaac_lime_rl
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Train our hand-written RL agents (PPO, SAC, DQN from reinforcement_learning/)
# on TurtleBot3 Lime navigation (with Bias-Aware EKF sensor fusion) or 6-DoF
# SARA arm reaching. Supports multi-seed job arrays (--array=0-4).
# Submit from the repository root.
#
# Examples:
#   # 5-seed PPO navigation with EKF sensor fusion + ablation:
#   tools/submit.sh --array=0-4 --export=ALL,TASK=nav,ALGO=ppo,OBS_SOURCE=ekf_fused,ITERS=100 slurms/isaac_lime_rl.sh
#
#   # SAC on 6-DoF SARA arm reaching:
#   tools/submit.sh --export=ALL,TASK=arm,ALGO=sac,ITERS=80 slurms/isaac_lime_rl.sh
#
#   # Run inside Isaac Sim 6.2 Singularity on an RTX node (the GPU class rtx of your site file;
#   # run "source tools/env.sh" in your shell first):
#   tools/submit.sh --partition="$IMV_GPU_PARTITION_RTX" --constraint="${IMV_GPU_CONSTRAINT_RTX:?set it in your site file}" --export=ALL,TASK=nav,ALGO=ppo,BACKEND=isaac,ITERS=30 slurms/isaac_lime_rl.sh
#
# Variables:
#   TASK        nav (LimeNavEnv + EKF fusion, default) or arm (LimeArmReachEnv)
#   ALGO        ppo (default), sac, or dqn (dqn for nav only)
#   OBS_SOURCE  ekf_fused (default), truth, or raw_odom (for TASK=nav)
#   BACKEND     twin (default, fast GPU torch + CPU twin) or isaac (Singularity Isaac Sim 6.2)
#   ITERS       training iterations (default: 60)
#   N_STEPS     PPO rollout steps per iteration (default: 1024)
#   SEED        random seed (default: SLURM_ARRAY_TASK_ID or 42)
#   OUT_ROOT    root directory for checkpoints, TensorBoard & Rerun .rrd (default: $HOME/isaac_lime_runs/rl)

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"
[[ -f pixi.toml && -d isaac-sim && -d reinforcement_learning ]] || {
    echo "[isaac_lime_rl] $PWD is not this repository. Submit from the repository root." >&2
    exit 2
}

TASK=${TASK:-nav}
ALGO=${ALGO:-ppo}
OBS_SOURCE=${OBS_SOURCE:-ekf_fused}
BACKEND=${BACKEND:-twin}
ITERS=${ITERS:-60}
N_STEPS=${N_STEPS:-1024}
SEED=${SEED:-${SLURM_ARRAY_TASK_ID:-42}}
OUT_ROOT=${OUT_ROOT:-$HOME/isaac_lime_runs/rl}
RUN_DIR="$OUT_ROOT/${TASK}_${ALGO}_${OBS_SOURCE}/seed${SEED}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$RUN_DIR"

if [[ "$TASK" == "nav" ]]; then
    SCRIPT="isaac-sim/tutorials/04_rl_navigation_ppo_sac.py"
    TASK_FLAGS=(--algo "$ALGO" --obs-source "$OBS_SOURCE" --compare-fusion)
elif [[ "$TASK" == "arm" ]]; then
    SCRIPT="isaac-sim/tutorials/05_rl_arm_reaching_ppo_sac.py"
    TASK_FLAGS=(--algo "$ALGO")
else
    echo "[isaac_lime_rl] TASK=$TASK invalid. Use nav or arm." >&2
    exit 2
fi

if [[ "$BACKEND" == "twin" ]]; then
    HOOK=$(pixi shell-hook --frozen --no-install) || { echo "[isaac_lime_rl] pixi shell-hook failed" >&2; exit 2; }
    eval "$HOOK"
fi

set -u
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-16}}

if [[ "$BACKEND" == "twin" ]]; then
    python - <<'PREFLIGHT_PY' || exit 2
import sys, torch
if torch.cuda.is_available():
    try:
        torch.ones(4, device="cuda").sum().item()
        print(f"[isaac_lime_rl] torch {torch.__version__}  gpu {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        sys.stderr.write(f"[isaac_lime_rl] {torch.cuda.get_device_name(0)} unsupported by torch ({type(exc).__name__}). Avoid V100.\n")
        raise SystemExit(1)
else:
    print(f"[isaac_lime_rl] torch {torch.__version__}  device=cpu")
PREFLIGHT_PY
fi

echo "[isaac_lime_rl] task=$TASK algo=$ALGO obs=$OBS_SOURCE backend=$BACKEND iters=$ITERS seed=$SEED node=$(hostname -f) out=$RUN_DIR"

if [[ "$BACKEND" == "isaac" ]]; then
    isaac-sim/singularity/run_isaac.sh "$SCRIPT" \
        "${TASK_FLAGS[@]}" --backend isaac --iters "$ITERS" --n-steps "$N_STEPS" --seed "$SEED" --out "$RUN_DIR" --test
    STATUS=$?
else
    python "$SCRIPT" \
        "${TASK_FLAGS[@]}" --backend twin --iters "$ITERS" --n-steps "$N_STEPS" --seed "$SEED" --out "$RUN_DIR" --test
    STATUS=$?
fi

# Export recorded evaluation episodes + TensorBoard logs to Rerun .rrd for macOS browser viewing
PG_PY="$PWD/third_party/mujoco_playground/.venv/bin/python"
if [[ -x "$PG_PY" ]]; then
    "$PG_PY" isaac-sim/tools/export_rerun.py "$RUN_DIR" || true
    TB_SUB=$(find "$RUN_DIR/tb" -maxdepth 2 -type f -name 'events.out.tfevents.*' -printf '%h\n' 2>/dev/null | head -1 || true)
    if [[ -n "$TB_SUB" && -f tools/tb_to_rrd.py ]]; then
        "$PG_PY" tools/tb_to_rrd.py "$TB_SUB" || true
    fi
fi

echo "[isaac_lime_rl] done (exit $STATUS). View on macOS:"
echo "  tools/submit.sh --export=ALL,MODE=rerun,RUN_DIR=$RUN_DIR slurms/isaac_lime_view.sh"
exit "$STATUS"
