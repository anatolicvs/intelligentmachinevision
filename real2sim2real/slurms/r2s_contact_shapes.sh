#!/bin/bash
#SBATCH --time=0-03:30:00
#SBATCH --nodes=1
# GPU: uses all GPUs of the node
#SBATCH --job-name=r2s_shapes
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# How detailed must contact shapes be? (real2sim2real/experiments/contact_shapes.py) From the repository root:
#
#   sbatch --export=ALL,SCENE=ROBOT_DIR,OUT=FOLDER real2sim2real/slurms/r2s_contact_shapes.sh
#
# 1. Three versions of the scene: as scanned, only the hand touches, boxes and cylinders everywhere.
# 2. Speed and memory of each version, on one GPU each.
# 3. PPO learns the lift in each simple version (SEEDS, MINUTES). The test runs in the scene as scanned.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
R2S=$IMV_DATA/real2sim2real; PY=$R2S/envs/dexrl/bin/python
: "${SCENE:?set SCENE to the robot stage of a scene}" "${OUT:?set OUT to the output folder}"
mkdir -p "$OUT/runs" "$OUT/code"
cp -r real2sim2real reinforcement_learning "$OUT/code/"                     # later edits do not change this job
export PYTHONPATH=$OUT/code PYTHONNOUSERSITE=1 WARP_CACHE_PATH=$R2S/warp_cache
TB=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}/real2sim2real_contact_shapes; mkdir -p "$TB"; ln -sfn "$OUT/runs" "$TB/$(basename "$OUT")"
SHAPES="$PY -W ignore -m real2sim2real.experiments.contact_shapes"
[[ -d $OUT/hand ]] || $SHAPES simplify "$SCENE" "$OUT/hand" finger ee_base > "$OUT/hand.txt" &
[[ -d $OUT/boxes ]] || $SHAPES simplify "$SCENE" "$OUT/boxes" > "$OUT/boxes.txt" &
wait
N=$(nvidia-smi -L | wc -l); nvidia-smi -L
k=0
for s in "scanned=$SCENE" "hand=$OUT/hand" "boxes=$OUT/boxes"; do            # one GPU type, one scene per GPU
  CUDA_VISIBLE_DEVICES=$((k % N)) $SHAPES speed "$OUT/speed_${s%%=*}.json" "$s" &
  k=$((k + 1)); if (( k % N == 0 )); then wait; fi
done
wait
jobs_list=(); for v in hand boxes; do for seed in ${SEEDS:-0 1 2 3}; do jobs_list+=("$v $seed"); done; done
worker() { local k v seed
  for ((k = $1; k < ${#jobs_list[@]}; k += N)); do
    read -r v seed <<< "${jobs_list[$k]}"
    [[ -f $OUT/runs/${v}_seed$seed/run.json ]] || CUDA_VISIBLE_DEVICES=$1 "$PY" -W ignore -m real2sim2real.rl_bench.train --algo ppo --seed "$seed" \
      --minutes "${MINUTES:-60}" --robot-dir "$OUT/$v" --run-dir "$OUT/runs/${v}_seed$seed" > "$OUT/runs/${v}_seed$seed.log" 2>&1 || echo "FAILED $v $seed"
  done; }
for ((g = 0; g < N; g++)); do worker "$g" & done; wait
"$PY" -W ignore -m real2sim2real.rl_bench.evaluate --robot-dir "$SCENE" --runs "$OUT"/runs/*_seed?/ --episodes "${EPISODES:-200}" \
  --workers "$(env -u OMP_NUM_THREADS nproc)" --out "$OUT/transfer.json"
echo "[shapes] done"
