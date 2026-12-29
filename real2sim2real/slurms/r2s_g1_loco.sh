#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# GPU: uses all GPUs of the node: one PPO seed per GPU, the evaluation on all cores
#SBATCH --job-name=r2s_g1_loco
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# G1 walking policy of the Real-to-Sim-to-Real testbed (real2sim2real/robots/g1_loco). From the repository root:
#
#   sbatch real2sim2real/slurms/r2s_g1_loco.sh
#   sbatch --time=0-00:40:00 --export=ALL,STAGES=bench real2sim2real/slurms/r2s_g1_loco.sh
#   sbatch --export=ALL,STAGES="train eval report",STEPS=400000000,NUM_ENVS=8192 real2sim2real/slurms/r2s_g1_loco.sh
#
# Install once, with internet: bash real2sim2real/envs/g1loco.sh && bash real2sim2real/envs/core.sh
#
# Stages:
#   bench   environment steps per second of the MJX task (back ends jax and warp, three batch sizes), one GPU each
#   train   one Brax PPO run per GPU (seeds 0..N-1), TensorBoard in $TENSORBOARD_ROOT/real2sim2real_g1_loco;
#           each run exports policy.onnx with its checks (export.py)
#   export  ONNX export for runs without policy_meta.json (all runs with FORCE_EXPORT=1), from params.pkl or the
#           last saved parameters
#   eval    CPU MuJoCo sim2sim test of each run: 100 episodes x 20 s, without and with 0.3 kg in one hand
#   report  pick the run with the fewest falls, copy it to $R2S_G1_LOCO, write real2sim2real/results/g1_loco.json
# Variables: STEPS (PPO steps per run), NUM_ENVS (parallel environments, one value per GPU, cycled), IMPL (jax or
# warp), EPISODES, RUNS_DIR (default: a new folder per job), RESULTS (the results file), R2S_G1_LOCO (where the
# selected policy goes), BENCH_DIR (bench files for the report, default $R2S_G1_LOCO/bench).
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
STAGES=${STAGES:-"train eval report"}
JOB=${SLURM_JOB_ID:-local}
GPY=$IMV_DATA/real2sim2real/envs/g1loco/bin/python
CPY=$IMV_DATA/real2sim2real/envs/core/bin/python
export R2S_G1_LOCO=${R2S_G1_LOCO:-$IMV_DATA/real2sim2real/g1_loco}
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export JAX_COMPILATION_CACHE_DIR=$IMV_DATA/real2sim2real/jax_cache
export WARP_CACHE_PATH=$IMV_DATA/real2sim2real/warp_cache
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}
export MUJOCO_GL=egl
RUNS=${RUNS_DIR:-$R2S_G1_LOCO/runs/job_$JOB}
mkdir -p "$RUNS"
# Each job runs its own copy of the code, so later edits of the working tree do not change it.
CODE=$RUNS/code_$JOB
mkdir -p "$CODE" && cp -r real2sim2real "$CODE"/ && find "$CODE" -name __pycache__ -prune -exec rm -rf {} +
export PYTHONPATH=$CODE R2S_MENAGERIE=$REPO/third_party/mujoco_menagerie
NGPU=$(nvidia-smi -L | wc -l)
NCPU=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
echo "[g1_loco] job $JOB, $NGPU GPUs, $NCPU cores, runs in $RUNS"
nvidia-smi -L
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 30 \
  > "$RUNS/gpu_util_$JOB.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

for stage in $STAGES; do
  echo "[g1_loco] stage $stage $(date -Is)"
  case $stage in
    bench)
      combos=("jax 8192 16384" "warp 8192 16384" "jax 32768" "warp 32768")
      pids=()
      for i in $(seq 0 $((NGPU - 1))); do
        read -r impl envs <<< "${combos[$((i % 4))]}"
        CUDA_VISIBLE_DEVICES=$i "$GPY" -m real2sim2real.robots.g1_loco.bench --out "$RUNS/bench_gpu$i.json" \
          --impl "$impl" --num-envs $envs > "$RUNS/bench_gpu$i.log" 2>&1 &
        pids+=($!)
      done
      wait "${pids[@]}" || true   # a plain "wait" would also wait for the nvidia-smi logger
      cat "$RUNS"/bench_gpu*.json ;;
    train)
      read -r -a envs_list <<< "${NUM_ENVS:-8192 8192 16384 16384}"
      pids=()
      for i in $(seq 0 $((NGPU - 1))); do
        CUDA_VISIBLE_DEVICES=$i "$GPY" -m real2sim2real.robots.g1_loco.train --run-dir "$RUNS/seed$i" --seed "$i" \
          --num-timesteps "${STEPS:-600000000}" --num-envs "${envs_list[$((i % ${#envs_list[@]}))]}" \
          --impl "${IMPL:-warp}" \
          > "$RUNS/train_seed$i.log" 2>&1 &
        pids+=($!)
      done
      fail=0
      for pid in "${pids[@]}"; do wait "$pid" || fail=$((fail + 1)); done
      echo "[g1_loco] training runs failed: $fail of $NGPU"
      tail -n 3 "$RUNS"/train_seed*.log ;;
    export)
      for d in "$RUNS"/seed*; do
        if [[ ! -f $d/policy_meta.json || ${FORCE_EXPORT:-0} == 1 ]]; then
          last=$d/params.pkl
          [[ -f $last ]] || last=$(ls "$d"/params/params_*.pkl 2>/dev/null | tail -n 1 || true)
          if [[ -n $last ]]; then
            CUDA_VISIBLE_DEVICES=0 "$GPY" -m real2sim2real.robots.g1_loco.export --run-dir "$d" --params "$last"
          fi
        fi
      done ;;
    eval)
      for d in "$RUNS"/seed*; do
        if [[ -f $d/policy.onnx ]]; then
          "$CPY" -m real2sim2real.robots.g1_loco.evaluate run --onnx "$d/policy.onnx" --out "$d/eval.json" \
            --episodes "${EPISODES:-100}" --workers "$NCPU"
        fi
      done ;;
    report)
      "$CPY" -m real2sim2real.robots.g1_loco.evaluate report --runs "$RUNS"/seed* \
        --out "${RESULTS:-$REPO/real2sim2real/results/g1_loco.json}" --select-best "$R2S_G1_LOCO" \
        --bench $(ls "${BENCH_DIR:-$R2S_G1_LOCO/bench}"/bench_gpu*.json 2>/dev/null || true) ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo "[g1_loco] done $(date -Is)"
