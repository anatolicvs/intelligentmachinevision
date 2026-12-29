#!/bin/bash
#SBATCH --time=0-05:00:00
#SBATCH --nodes=1
# GPU: uses all GPUs of the node: one run per GPU at a time, the test on all cores
#SBATCH --job-name=r2s_rl_bench
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# PPO, PPO with a KL stop, SAC and TD3 on the lift task of a scanned scene (real2sim2real/rl_bench). From the repository root:
#
#   sbatch --export=ALL,SCENE=FOLDER real2sim2real/slurms/r2s_rl_bench.sh
#
# Every run has one GPU alone and the same training time, so the learners share nothing but the scene.
# Install once, with internet: bash real2sim2real/envs/dexrl.sh
# Variables: SCENE (robot stage of a scene), ALGOS, SEEDS, MINUTES, EPISODES, RUNS_DIR, REFERENCE (finished runs of
# real2sim2real/rl for the same test), RESULTS.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
R2S=$IMV_DATA/real2sim2real
PY=$R2S/envs/dexrl/bin/python
: "${SCENE:?set SCENE to the robot stage of a scene}"
RUNS=${RUNS_DIR:-$R2S/rl_bench/runs/job_${SLURM_JOB_ID:-local}}
mkdir -p "$RUNS"
CODE=$RUNS/code                                          # later edits of the working tree do not change this job
mkdir -p "$CODE" && cp -r real2sim2real reinforcement_learning "$CODE"/
export PYTHONPATH=$CODE PYTHONNOUSERSITE=1 WARP_CACHE_PATH=$R2S/warp_cache
TB=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}/real2sim2real_rl_bench
mkdir -p "$TB" && ln -sfn "$RUNS" "$TB/$(basename "$RUNS")"
NGPU=$(nvidia-smi -L | wc -l)
nvidia-smi -L
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$RUNS/gpu_util.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

jobs_list=()
for seed in ${SEEDS:-0 1 2 3}; do for algo in ${ALGOS:-ppo ppo_kl_stop sac td3}; do jobs_list+=("$algo $seed"); done; done
worker() {                                               # GPU g takes every NGPU-th run
  local g=$1 k algo seed
  for ((k = g; k < ${#jobs_list[@]}; k += NGPU)); do
    read -r algo seed <<< "${jobs_list[$k]}"
    [[ -f $RUNS/${algo}_seed$seed/run.json ]] && continue
    CUDA_VISIBLE_DEVICES=$g "$PY" -W ignore -m real2sim2real.rl_bench.train --algo "$algo" --seed "$seed" --minutes "${MINUTES:-30}" \
      --robot-dir "$SCENE" --run-dir "$RUNS/${algo}_seed$seed" > "$RUNS/${algo}_seed$seed.log" 2>&1 || echo "[rl_bench] FAILED $algo $seed"
  done
}
for ((g = 0; g < NGPU; g++)); do worker "$g" & pids[g]=$!; done
wait "${pids[@]}"
finished=()
for d in "$RUNS"/*_seed*/; do [[ -f $d/run.json ]] && finished+=("${d%/}"); done
# shellcheck disable=SC2086
"$PY" -W ignore -m real2sim2real.rl_bench.evaluate --robot-dir "$SCENE" --runs "${finished[@]}" ${REFERENCE:-} --episodes "${EPISODES:-200}" \
  --workers "$(env -u OMP_NUM_THREADS nproc)" --out "${RESULTS:-$RUNS/results.json}"
echo "[rl_bench] done"
