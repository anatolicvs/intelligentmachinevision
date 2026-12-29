#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# GPU: uses all GPUs of the node: one PPO seed per GPU, the evaluation on all cores
#SBATCH --job-name=r2s_rl
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Lift policy of the OpenArm on a scanned scene (real2sim2real/rl), PPO of DexRL. From the repository root:
#
#   sbatch real2sim2real/slurms/r2s_rl.sh
#   sbatch --export=ALL,STAGES=eval,RUNS_DIR=FOLDER real2sim2real/slurms/r2s_rl.sh
#
# Install once, with internet: bash real2sim2real/envs/dexrl.sh
#
# Stages:
#   train  one PPO run per GPU (seeds 0..N-1); TensorBoard in $TENSORBOARD_ROOT/real2sim2real_rl
#   eval   each policy and the scripted pick in MuJoCo C, same target places, five frictions; writes RESULTS
# Variables: SCENE (robot stage of a scene), UPDATES, NUM_ENVS, EXTRA (more recipe words), EPISODES (target places),
# RUNS_DIR (default: a new folder per job), RESULTS.
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
STAGES=${STAGES:-"train eval"}
JOB=${SLURM_JOB_ID:-local}
R2S=$IMV_DATA/real2sim2real
PY=$R2S/envs/dexrl/bin/python
SCENE=${SCENE:-$R2S/openarm_release/video/robot.openarm}
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export WARP_CACHE_PATH=$R2S/warp_cache WANDB_MODE=disabled
RUNS=${RUNS_DIR:-$R2S/rl/runs/job_$JOB}
mkdir -p "$RUNS"
# Each job runs its own copy of the code, so later edits of the working tree do not change it.
CODE=$RUNS/code_$JOB
mkdir -p "$CODE" && cp -r real2sim2real "$CODE"/ && find "$CODE" -name __pycache__ -prune -exec rm -rf {} +
export PYTHONPATH=$CODE
NGPU=$(nvidia-smi -L | wc -l)
NCPU=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
echo "[rl] job $JOB, $NGPU GPUs, $NCPU cores, runs in $RUNS"
nvidia-smi -L
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 30 > "$RUNS/gpu_util_$JOB.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

for stage in $STAGES; do
  echo "[rl] stage $stage $(date -Is)"
  case $stage in
    train)
      pids=()
      for i in $(seq 0 $((NGPU - 1))); do
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES=$i "$PY" -W ignore -m real2sim2real.rl.train --robot-dir "$SCENE" --run-dir "$RUNS/seed$i" --seed "$i" \
          --num-envs "${NUM_ENVS:-8192}" "algo_cfg.num_updates=${UPDATES:-1000}" ${EXTRA:-} > "$RUNS/train_seed$i.log" 2>&1 &
        pids+=($!)
      done
      fail=0
      for pid in "${pids[@]}"; do wait "$pid" || fail=$((fail + 1)); done
      echo "[rl] training runs failed: $fail of $NGPU"
      grep -h "^\[ *[0-9]" "$RUNS"/train_seed*.log | tail -n 4 | cut -c1-200 ;;
    eval)
      runs=()
      for d in "$RUNS"/seed*; do [[ -f $d/COMPLETE ]] && runs+=("$d"); done
      "$PY" -W ignore -m real2sim2real.rl.evaluate --robot-dir "$SCENE" --runs "${runs[@]}" --episodes "${EPISODES:-200}" \
        --workers "$NCPU" --out "${RESULTS:-$REPO/real2sim2real/results/openarm_rl_lift.json}" ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo "[rl] done $(date -Is)"
