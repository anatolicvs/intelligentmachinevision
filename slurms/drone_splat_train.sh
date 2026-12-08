#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
# imv-gpu: default  # any GPU of the class; uses all GPUs of the node, one scene run for each GPU
#SBATCH --job-name=drone_splat_train
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Part 1 of the splat lesson (integrations/drone_mujoco/splat/README.md): train the gsplat scenes.
# Submit from the repository root (install first: bash integrations/mujofil/install.sh and
# python -m integrations.drone_mujoco.splat.fetch_scenes):
#
#   tools/submit.sh slurms/drone_splat_train.sh
#
# RUNS lists SCENE:STEPS pairs. The job hands them to the GPUs of the node in turn (run i on GPU i mod G) and
# runs one queue for each GPU at the same time. $R/gpu_util.csv records the use of each GPU every 30 s.
# Results: $SPLAT_ROOT/runs/SCENE_STEPS/{splats.pt,result.json} and results/gsplat_scenes_TAG.json.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
S=${SPLAT_ROOT:-$IMV_DATA/drone_splat}
PY=${PY:-${MUJOFIL_ROOT:-$IMV_DATA/mujofil}/venv/bin/python}
RUNS=${RUNS:-garden:30000 room:30000 garden:7000 room:7000}
JOB=${SLURM_JOB_ID:-local}
R=$S/jobs/$JOB
OUT=$REPO/integrations/drone_mujoco/splat/results
mkdir -p "$R" "$OUT" "$S/runs"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
unset PYTHONPATH
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv > "$R/gpus.csv"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$R/gpu_util.csv" &
SMI=$!
G=$(nvidia-smi -L | wc -l)
read -r -a runs <<< "$RUNS"
for ((g = 0; g < G; g++)); do
  (
    for ((i = g; i < ${#runs[@]}; i += G)); do
      scene=${runs[i]%%:*}
      steps=${runs[i]##*:}
      name=${scene}_$((steps / 1000))k
      CUDA_VISIBLE_DEVICES=$g "$PY" -m integrations.drone_mujoco.splat.train_splat \
        --scene "$S/data/m360/$scene" --images images_4 --steps "$steps" --out "$S/runs/$name" \
        > "$R/$name.log" 2>&1
      echo "$name exit $? on GPU $g" >> "$R/status.txt"
    done
  ) &
done
wait $(jobs -p | grep -v "^$SMI$")
kill "$SMI"
TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 | tr 'A-Z' 'a-z' | grep -oE 'h200|h100|a100|l40s|v100|a40|a6000' | head -1)
"$PY" -m integrations.drone_mujoco.splat.collect_results gsplat --runs "$S/runs" --job "$JOB" \
  --util "$R/gpu_util.csv" --out "$OUT/gsplat_scenes_${TAG:-gpu}.json"
cat "$R/status.txt"
