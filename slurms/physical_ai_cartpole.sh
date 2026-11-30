#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=physical_ai_cartpole
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Stretch lesson S1 of physical_ai/: train the Isaac Lab 3.0 cartpole (task Isaac-Cartpole, RSL-RL PPO, Newton
# MuJoCo-Warp physics) natively, without a container, in the Isaac Lab venv of integrations/rp1/. Then roll out
# the trained policy, a zero action and a random action in the same environment and record every transition.
# Lesson: physical_ai/lessonS1_isaaclab_cartpole/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/physical_ai_cartpole.sh                                 # seed 42: short and full, tests
#   tools/submit.sh --export=ALL,RUNS=short,TESTS=0 slurms/physical_ai_cartpole.sh # 64 worlds, 50 iterations only
#   tools/submit.sh --export=ALL,SEEDS="42 1 2 3 4" slurms/physical_ai_cartpole.sh # the five seeds of the README
# The strict tests read the records of full_s42, short_s42 and short_s2: run seed 2 once before TESTS=1 alone.
#
# Variables:
#   RUNS       short and/or full. Default "short full". short = 64 worlds x 50 iterations, full = 4096 x 150.
#   SEEDS      training seeds. Default 42 (the seed of the reference runs).
#   EVAL_ENVS  worlds of the evaluation rollouts (one episode each). Default 1024. EVAL_SEED default 123.
#   REPORT     1 (default): run.py --gpu and run.py in the pixi environment pora write the figures, results_gpu.json
#              and results.json of the lesson.
#   TESTS      1 (default): the lesson tests (our solution in strict mode, then the scaffold) and the citations.
#   RP1_ROOT   the Isaac Lab workspace of integrations/rp1/. Default $IMV_DATA/rp1
#   OUT        the data folder. Default $IMV_DATA/physical_ai/lessonS1
# Install the venv one time on a node with internet: bash integrations/rp1/install_upstream_train.sh
# The class marker "# imv-gpu: default" lets tools/submit.sh add the partition and the GPU constraint of your
# site file. V100 GPUs (compute capability 7.0) cannot run the torch build of the venv: keep the class default.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
RP1_ROOT=${RP1_ROOT:-$IMV_DATA/rp1}
IL=$RP1_ROOT/train_ws/IsaacLab-3.0.0
PY=$RP1_ROOT/train_ws/roboparty_train/.venv/bin/python
OUT=${OUT:-$IMV_DATA/physical_ai/lessonS1}
RUNS=${RUNS:-short full}
SEEDS=${SEEDS:-42}
EVAL_ENVS=${EVAL_ENVS:-1024}
EVAL_SEED=${EVAL_SEED:-123}
REPORT=${REPORT:-1}
TESTS=${TESTS:-1}
SIDE=$REPO/physical_ai/lessonS1_isaaclab_cartpole/isaaclab_side.py
TAG=[physical_ai_cartpole]

[[ -x $PY ]] || { echo "$TAG $PY is missing. Run: bash integrations/rp1/install_upstream_train.sh" >&2; exit 2; }
[[ -f $IL/scripts/reinforcement_learning/train.py ]] || { echo "$TAG no Isaac Lab 3.0.0 in $IL" >&2; exit 2; }

export PYTHONDONTWRITEBYTECODE=1          # keep the upstream clones clean
export PYTHONNOUSERSITE=1
export WANDB_MODE=disabled
export WARP_CACHE_PATH=$OUT/warp_cache
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_physical_ai_cartpole
mkdir -p "$OUT/runs" "$OUT/eval" "$WARP_CACHE_PATH"

echo "$TAG step 1: GPU check"
"$PY" - <<'PREFLIGHT_PY' || exit 2
import sys, torch
try:
    torch.ones(4, device="cuda").sum().item()
except Exception as exc:
    sys.stderr.write(f"[physical_ai_cartpole] this node cannot run torch {torch.__version__}: {exc}\n")
    raise SystemExit(1)
print(f"[physical_ai_cartpole] torch {torch.__version__}, gpu {torch.cuda.get_device_name(0)}, "
      f"compute capability {'.'.join(map(str, torch.cuda.get_device_capability(0)))}")
PREFLIGHT_PY
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "$TAG job ${SLURM_JOB_ID:-local}, glibc $(ldd --version | head -1 | awk '{print $NF}'), runs '$RUNS', seeds '$SEEDS'"
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader || true
"$PY" - <<'VERSIONS_PY'
import importlib.metadata as md
names = ("torch", "isaaclab", "isaaclab-newton", "isaaclab-rl", "isaaclab-tasks", "newton", "mujoco-warp",
         "warp-lang", "rsl-rl-lib", "tensorboard")
print("[physical_ai_cartpole] versions " + ", ".join(f"{n} {md.version(n)}" for n in names))
VERSIONS_PY

echo "$TAG step 2: asset wrapper (references Newton's Apache-2.0 cartpole_single_pendulum.usda)"
"$PY" "$SIDE" asset --usd-out "$OUT/cartpole.usda" --out "$OUT/asset.json" || exit 1

status=0
for RUN in $RUNS; do
    case $RUN in
        short) NUM_ENVS=64; ITERS=50 ;;
        full) NUM_ENVS=4096; ITERS=150 ;;
        *) echo "$TAG unknown run '$RUN'" >&2; exit 2 ;;
    esac
    for SEED in $SEEDS; do
        NAME=${RUN}_s${SEED}
        echo "$TAG step 3: train $NAME ($NUM_ENVS worlds, $ITERS iterations, seed $SEED; upstream train.py)"
        cd "$OUT/runs" || exit 1
        START=$(date +%s%N)
        "$PY" "$IL/scripts/reinforcement_learning/train.py" --rl_library rsl_rl --task Isaac-Cartpole \
            --num_envs "$NUM_ENVS" --max_iterations "$ITERS" --seed "$SEED" --run_name "$NAME" \
            --logger tensorboard --viz none \
            "env.scene.robot.spawn.usd_path=$OUT/cartpole.usda" env.scene.ground=None \
            > "$OUT/runs/$NAME.log" 2>&1
        TRAIN_STATUS=$?
        WALL=$(awk -v a="$START" -v b="$(date +%s%N)" 'BEGIN { printf "%.1f", (b - a) / 1e9 }')
        RUN_DIR=$(ls -dt "$OUT"/runs/logs/rsl_rl/cartpole/*_"$NAME" 2>/dev/null | head -1)
        LAST=$(ls -v "$RUN_DIR"/model_*.pt 2>/dev/null | tail -1)
        echo "$TAG $NAME: exit $TRAIN_STATUS, wall ${WALL} s, $(grep -E '^Training time:' "$OUT/runs/$NAME.log" | tail -1)"
        grep -E 'Mean reward:|Mean episode length:' "$OUT/runs/$NAME.log" | tail -2
        if [[ $TRAIN_STATUS -ne 0 || -z $LAST ]]; then
            echo "$TAG $NAME failed. Last lines of $OUT/runs/$NAME.log:" >&2
            tail -40 "$OUT/runs/$NAME.log" >&2
            status=1
            continue
        fi
        echo "{\"name\": \"$NAME\", \"run\": \"$RUN\", \"seed\": $SEED, \"num_envs\": $NUM_ENVS, \"iterations\": $ITERS," \
             "\"wall_s\": $WALL, \"job\": \"${SLURM_JOB_ID:-local}\", \"gpu\": \"$GPU\", \"run_dir\": \"$RUN_DIR\"," \
             "\"checkpoint\": \"$LAST\"}" > "$OUT/runs/$NAME.json"
        "$PY" "$SIDE" report --run "$RUN_DIR" --out "$OUT/runs/$NAME.report.json" || status=1

        echo "$TAG step 4: evaluate $NAME ($EVAL_ENVS worlds: policy, zero action, random action)"
        cd "$REPO" || exit 1
        "$PY" "$SIDE" evaluate --checkpoint "$LAST" --usd "$OUT/cartpole.usda" --num-envs "$EVAL_ENVS" \
            --seed "$EVAL_SEED" --out-npz "$OUT/eval/$NAME.npz" --out "$OUT/eval/$NAME.json" \
            > "$OUT/eval/$NAME.log" 2>&1 || { echo "$TAG evaluation of $NAME failed" >&2; tail -40 "$OUT/eval/$NAME.log" >&2; status=1; }
        grep -E '^\[isaaclab_side\]' "$OUT/eval/$NAME.log" || true
    done
done

cd "$REPO" || exit 1
LESSON=physical_ai/lessonS1_isaaclab_cartpole
if [[ $REPORT == 1 ]]; then
    echo "$TAG step 5: figures, results_gpu.json and results.json (pixi environment pora)"
    pixi run --frozen -e pora python $LESSON/run.py --gpu || status=1
    START=$(date +%s)
    CUDA_VISIBLE_DEVICES="" pixi run --frozen -e pora python $LESSON/run.py || status=1
    echo "$TAG run.py (CPU part): $(( $(date +%s) - START )) s"
fi
if [[ $TESTS == 1 ]]; then
    echo "$TAG step 6: tests of our solution (strict), the scaffold, the citations"
    CUDA_VISIBLE_DEVICES="" PAI_STRICT=1 pixi run --frozen -e pora python -m pytest $LESSON/tests -q \
        -p no:cacheprovider --durations=5 || status=1
    CUDA_VISIBLE_DEVICES="" PAI_TARGET=exercise pixi run --frozen -e pora python -m pytest $LESSON/tests -q \
        -p no:cacheprovider || status=1
    pixi run --frozen -e pora python $LESSON/run.py --cite || status=1
fi
echo "$TAG done, status $status"
exit $status
