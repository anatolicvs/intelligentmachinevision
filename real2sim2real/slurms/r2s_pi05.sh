#!/bin/bash
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
# GPU: one LoRA seed per GPU; all GPUs of the node
#SBATCH --job-name=r2s_pi05
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# pi0.5 LoRA controllers for the TidyBot or the G1 in a testbed scene (real2sim2real/README.md). From the repository root:
#
#   sbatch real2sim2real/slurms/r2s_pi05.sh
#   sbatch --export=ALL,SCENE=...scenes/kitchen_r2s,EVAL_SCENE=...scenes/tabletop_r2s,TAG=xscene real2sim2real/slurms/r2s_pi05.sh
#   sbatch --time=02:00:00 --export=ALL,N_DEMOS=20,STEPS=200,SEEDS=0,EVAL_SEEDS="1000 1010",TAG=pilot real2sim2real/slurms/r2s_pi05.sh
#
# Install once: bash real2sim2real/envs/core.sh; the openpi environment of slurms/openpi_finetune.sh with the
# pi05_base and pi05_droid checkpoints (vla/tools/openpi_fetch_checkpoint.py); tensorboardX in that environment.
#
# Stages (STAGES): demos (scripted expert, CPU pool), convert (LeRobot dataset), stats (normalization),
# train (one seed per GPU), eval (one policy server per GPU, rollouts on held-out seeds), droid (zero-shot pi05_droid).
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
STAGES=${STAGES:-"demos convert stats train eval droid"}
SCENE=${SCENE:-$IMV_DATA/real2sim2real/scenes/tabletop_truth}
EVAL_SCENE=${EVAL_SCENE:-$SCENE}  # evaluate in another scene: the different-scene baseline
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
SERVE_MEM_FRACTION=${SERVE_MEM_FRACTION:-0.8}  # JAX share of a GPU for one policy server; the rest: cuBLAS, EGL rendering
LOADER_WORKERS=${LOADER_WORKERS:-2}  # processes per seed that read pictures; noisy pictures take longer to unpack
RESUME=${RESUME:-0}  # 1: train continues from the last finished checkpoint of each seed (after a stopped run)
export OPENPI_ROOT=${OPENPI_ROOT:-$IMV_DATA/openpi}
OPY=$OPENPI_ROOT/venv/bin/python
CPY=$IMV_DATA/real2sim2real/envs/core/bin/python
export PYTHONPATH=$REPO MUJOCO_GL=egl TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export HF_HOME=$OPENPI_ROOT/hf_home HF_LEROBOT_HOME=$OPENPI_ROOT/hf_home/lerobot OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data
export XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
OUT=$REPO/real2sim2real/results
NGPU=$(nvidia-smi -L | wc -l)
R=$IMV_DATA/real2sim2real/runs/pi05_${SLURM_JOB_ID:-local}
mkdir -p "$R" "$OUT"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$R/gpu_util.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT
# Only finished steps: a save cut short (for example by a full disk) leaves STEP.orbax-checkpoint-tmp-N.
ckpt() { ls -d "$OPENPI_ROOT/r2s/checkpoints/$CONFIG/$1"/[0-9]* 2>/dev/null | grep -E '/[0-9]+$' | sort -V | tail -1; }
wait_port() { for _ in $(seq 1 600); do (echo > /dev/tcp/127.0.0.1/$1) 2>/dev/null && return 0; sleep 2; done; return 1; }
for stage in $STAGES; do
  echo "[r2s_pi05] stage $stage $(date -Is)"
  case $stage in
    demos) "$CPY" -c "from real2sim2real.core import dispatch; from real2sim2real.core.bundle import SceneBundle
print(dispatch.run(SceneBundle('$SCENE'), '$DEMOS', {'n_episodes': $N_DEMOS, 'seed': $DEMO_SEED, 'workers': 60}))" || exit 1 ;;
    convert) "$OPY" -m real2sim2real.policy.to_lerobot --episodes "$SCENE/demos/$DEMOS" --repo-id "$REPO_ID" --robot-type "$ROBOT" \
        --writer-processes 24 --writer-threads 2 || exit 1 ;;
    stats) JAX_PLATFORMS=cpu "$OPY" -m real2sim2real.policy.openpi_r2s stats --config "$CONFIG" || exit 1 ;;
    train)
      i=0; PIDS=()
      for s in $SEEDS; do
        resume=()
        if [[ $RESUME == 1 ]]; then
          resume=(--resume)
          # A save cut short leaves STEP.orbax-checkpoint-tmp-N; keep it out of the run folder, do not delete it.
          for t in "$OPENPI_ROOT/r2s/checkpoints/$CONFIG/${TAG}_seed$s"/*.orbax-checkpoint-tmp-*; do
            [[ -e $t ]] || continue
            mkdir -p "$OPENPI_ROOT/r2s/partial/$CONFIG/${TAG}_seed$s" && mv "$t" "$OPENPI_ROOT/r2s/partial/$CONFIG/${TAG}_seed$s/"
          done
        fi
        CUDA_VISIBLE_DEVICES=$((i % NGPU)) "$OPY" -m real2sim2real.policy.openpi_r2s train --config "$CONFIG" \
          --exp-name "${TAG}_seed$s" --seed "$s" --steps "$STEPS" \
          --loader-workers "$LOADER_WORKERS" "${resume[@]}" > "$R/train_seed$s.log" 2>&1 &
        PIDS+=($!); i=$((i + 1))
      done
      wait "${PIDS[@]}"  # not a bare wait: the GPU monitor never ends
      for s in $SEEDS; do tail -2 "$R/train_seed$s.log"; done ;;
    eval)
      # Each rollout renders with MuJoCo EGL on the GPU of its server (CUDA_VISIBLE_DEVICES orders the EGL devices).
      # Without it all 4 x 12 render contexts land on GPU 0 (about 13 GB in job 26318537), and the seed-0 server,
      # with its JAX memory preallocated, could not create a cuBLAS handle. The servers keep SERVE_MEM_FRACTION.
      i=0
      for s in $SEEDS; do
        c=$(ckpt "${TAG}_seed$s"); port=$((8000 + i))
        CUDA_VISIBLE_DEVICES=$((i % NGPU)) XLA_PYTHON_CLIENT_MEM_FRACTION=$SERVE_MEM_FRACTION \
          "$OPY" -m real2sim2real.policy.openpi_r2s serve --config "$CONFIG" \
          --checkpoint "$c" --port $port > "$R/serve_seed$s.log" 2>&1 &
        echo $! > "$R/serve_seed$s.pid"
        i=$((i + 1))
      done
      i=0; PIDS=(); RUN_SEEDS=(); FAILED=()
      for s in $SEEDS; do
        port=$((8000 + i))
        if ! wait_port $port; then
          echo "[r2s_pi05] FAILED seed $s: server did not start" >&2; tail -20 "$R/serve_seed$s.log" >&2
          FAILED+=("$s"); i=$((i + 1)); continue
        fi
        rm -f "$OUT/pi05_${ROBOT}_${TAG}_seed$s.json"  # a result file of an older run must not pass as this one
        CUDA_VISIBLE_DEVICES=$((i % NGPU)) "$CPY" -m real2sim2real.policy.rollout --robot-dir "$EVAL_SCENE/robot/robot.$ROBOT" \
          --port $port --mode r2s --max-ticks "$MAX_TICKS" \
          --seeds $EVAL_SEEDS --workers 12 --label "${CONFIG}_${TAG}_seed$s" \
          --out "$OUT/pi05_${ROBOT}_${TAG}_seed$s.json" > "$R/eval_seed$s.log" 2>&1 &
        PIDS+=($!); RUN_SEEDS+=("$s"); i=$((i + 1))
      done
      # Wait for each rollout on its own: a bare `wait` of a list returns only the status of the last one.
      for k in "${!PIDS[@]}"; do
        s=${RUN_SEEDS[$k]}
        if wait "${PIDS[$k]}" && [[ -s $OUT/pi05_${ROBOT}_${TAG}_seed$s.json ]]; then
          tail -1 "$R/eval_seed$s.log"
        else
          echo "[r2s_pi05] FAILED seed $s: rollout exit or no result file; $R/eval_seed$s.log:" >&2
          tail -20 "$R/eval_seed$s.log" >&2; FAILED+=("$s")
        fi
      done
      for s in $SEEDS; do kill "$(cat "$R/serve_seed$s.pid")" 2>/dev/null; done
      if (( ${#FAILED[@]} )); then echo "[r2s_pi05] eval failed for seeds: ${FAILED[*]}" >&2; exit 1; fi ;;
    droid)
      CUDA_VISIBLE_DEVICES=0 "$OPY" "$OPENPI_ROOT/repo/scripts/serve_policy.py" --port 8100 policy:checkpoint \
        --policy.config=pi05_droid --policy.dir="$OPENPI_ROOT/checkpoints/pi05_droid" > "$R/serve_droid.log" 2>&1 &
      SRV=$!
      wait_port 8100 || { echo "[r2s_pi05] FAILED droid: server did not start" >&2; tail -20 "$R/serve_droid.log" >&2
                          kill $SRV 2>/dev/null; exit 1; }
      CUDA_VISIBLE_DEVICES=0 "$CPY" -m real2sim2real.policy.rollout --robot-dir "$EVAL_SCENE/robot/robot.$ROBOT" --port 8100 \
        --mode droid --max-ticks "$MAX_TICKS" \
        --seeds $EVAL_SEEDS --workers 12 --label "pi05_droid_zero_shot_${ROBOT}_${TAG}" --out "$OUT/pi05_droid_${ROBOT}_${TAG}.json"
      rc=$?
      kill $SRV 2>/dev/null
      (( rc == 0 )) || { echo "[r2s_pi05] FAILED droid rollout (exit $rc)" >&2; exit 1; } ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo "[r2s_pi05] done $(date -Is)"
