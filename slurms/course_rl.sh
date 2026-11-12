#!/bin/bash
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxgpu
#SBATCH --constraint="A100|L40S|H100|H200"
#SBATCH --job-name=course_rl
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Train one course RL agent (DQN, PPO or SAC) on one GPU node.
# Submit from the repository root.
#
#   sbatch slurms/course_rl.sh
#   sbatch --export=ALL,ALGO=sac slurms/course_rl.sh
#   sbatch --partition=hpcgwgpu --export=ALL,ALGO=ppo slurms/course_rl.sh
#
# Variables:
#   ALGO   dqn, ppo or sac. Default ppo. Starts scripts/train_$ALGO.py.
#
# Output: reinforcement_learning/logs/$ALGO/<run>/ (TensorBoard events and
# checkpoints). The scripts take no options; set hyperparameters in
# reinforcement_learning/exercises/ex*_config.py before you submit.
# Maxwell gives the full node to the job, thus no --gres line.
# The constraint keeps the job off V100 nodes. torch 2.14+cu130 has no sm_70
# kernels: on a V100 it reports a GPU, then stops at the first tensor operation.

set +u   # module and pixi hooks read unset variables

# Under sbatch, $0 is a copy in the Slurm spool directory. Thus use the
# submit directory.
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}" || exit 1
[[ -f pixi.toml && -d reinforcement_learning ]] || {
    echo "[course_rl] $PWD is not the repository root. Submit from the root." >&2
    exit 2; }

ALGO=${ALGO:-ppo}
[[ -f reinforcement_learning/scripts/train_$ALGO.py ]] || {
    echo "[course_rl] ALGO=$ALGO has no scripts/train_$ALGO.py. Use dqn, ppo or sac." >&2
    exit 2; }

[[ -f /etc/profile.d/modules.sh ]] && source /etc/profile.d/modules.sh
command -v module >/dev/null 2>&1 && { module load maxwell pixi 2>/dev/null || true; }
command -v pixi >/dev/null 2>&1 || {
    echo "[course_rl] pixi not found. Run: module load maxwell pixi" >&2
    exit 2; }
HOOK=$(pixi shell-hook --frozen --no-install) || {   # activate, never re-solve
    echo "[course_rl] pixi shell-hook failed in $PWD" >&2
    exit 2; }
eval "$HOOK"

set -u

# MuJoCo renders the evaluation videos off-screen. A compute node has no display.
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export SDL_VIDEODRIVER=${SDL_VIDEODRIVER:-dummy}   # pygame (CartPole) without a display
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-16}}

python - <<'PREFLIGHT_PY' || exit 2
import sys, torch, mujoco
if not torch.cuda.is_available():
    sys.stderr.write("[course_rl] torch sees no GPU. The script would train on CPU.\n")
    raise SystemExit(1)
try:
    torch.ones(4, device="cuda").sum().item()   # is_available() is True on a V100 too
except Exception as exc:
    sys.stderr.write(f"[course_rl] {torch.cuda.get_device_name(0)} cannot run this torch build: {type(exc).__name__}\n")
    sys.stderr.write(f"[course_rl] supported: {torch.cuda.get_arch_list()}. Do not use V100 nodes.\n")
    raise SystemExit(1)
print(f"[course_rl] torch {torch.__version__}  mujoco {mujoco.__version__}  gpu {torch.cuda.get_device_name(0)}")
# Training uses render_mode=None. Only eval --record_video needs a renderer.
# EGL failed on the login node max-wng032 on 2026-11-12, thus report it here.
try:
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='1'/></worldbody></mujoco>")
    mujoco.Renderer(m, 32, 32).close()
    print("[course_rl] off-screen render: ok")
except Exception as exc:
    print(f"[course_rl] off-screen render: not available on this node ({type(exc).__name__})")
PREFLIGHT_PY

echo "[course_rl] algo=$ALGO  node=$(hostname)  threads=$OMP_NUM_THREADS"
cd reinforcement_learning || exit 1
python scripts/train_"$ALGO".py
