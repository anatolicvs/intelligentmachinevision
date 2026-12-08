#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# imv-gpu: rtx  # a GPU with full graphics (rasterization) for the mujofil foreground; uses all GPUs of the node
#SBATCH --job-name=drone_splat_bench
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The speed part of the splat lesson (integrations/drone_mujoco/splat/README.md, sections 7 and 9) on a second GPU
# type: composite frames/s and the pixel-RL budget, without the perception experiment. Needs the splats of part 1
# (slurms/drone_splat_train.sh). Submit from the repository root:
#
#   tools/submit.sh slurms/drone_splat_bench.sh
#
# At the same time, one group for each GPU (a node with fewer GPUs runs the groups on GPU g mod G):
#   GPU 0  composite benchmark with the mujofil foreground (mujofil renders on the first EGL device only)
#   GPU 1  composite benchmark: plain, splat, hybrid (scene A)
#   GPU 2  composite benchmark: splat, hybrid (scene B, fewer Gaussians)
#   GPU 3  learner throughput of pixel PPO
# Then the budget table. $R/gpu_util.csv records the use of each GPU every 30 s.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
S=${SPLAT_ROOT:-$IMV_DATA/drone_splat}
M=${MUJOFIL_ROOT:-$IMV_DATA/mujofil}
PY=$M/venv/bin/python
A=${SCENE_A:-garden}
B=${SCENE_B:-room}
STEPS_TAG=${STEPS_TAG:-30k}
JOB=${SLURM_JOB_ID:-local}
R=$S/jobs/$JOB
OUT=$REPO/integrations/drone_mujoco/splat/results
mkdir -p "$R" "$OUT"
export PYTHONNOUSERSITE=1 MUJOFIL_QUIET=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2
export WARP_CACHE_PATH=$M/warp_cache
unset PYTHONPATH
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv > "$R/gpus.csv"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$R/gpu_util.csv" &
SMI=$!
TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 | tr 'A-Z' 'a-z' | grep -oE 'h200|h100|a100|l40s|v100|a40|a6000|rtx' | head -1)
TAG=${TAG:-gpu}
G=$(nvidia-smi -L | wc -l)
RUNA=$S/runs/${A}_$STEPS_TAG
RUNB=$S/runs/${B}_$STEPS_TAG
SA=$S/data/m360/$A
SB=$S/data/m360/$B
NS=${NS:-1 16 64 256 1024 4096}  # world counts; 4096 fills the GPU memory (owner's GPU rule)
t0=$(date +%s)
bench() {  # GPU, output, modes...
  local g=$(( $1 % G )) out=$2 run=$3 scene=$4
  shift 4
  CUDA_VISIBLE_DEVICES=$g "$PY" -m integrations.drone_mujoco.splat.bench_composite --modes "$@" --n $NS \
    --run "$run" --scene "$scene" --out "$out"
}

bench 0 "$R/composite_pbr.json" "$RUNA" "$SA" hybrid_pbr > "$R/gpu0.log" 2>&1 &
bench 1 "$R/composite_main.json" "$RUNA" "$SA" plain splat hybrid > "$R/gpu1.log" 2>&1 &
bench 2 "$OUT/composite_fps_${B}_$TAG.json" "$RUNB" "$SB" splat hybrid > "$R/gpu2.log" 2>&1 &
CUDA_VISIBLE_DEVICES=$(( 3 % G )) "$PY" -m integrations.drone_mujoco.splat.rl_budget learner \
  --out "$OUT/rl_learner_$TAG.json" > "$R/gpu3.log" 2>&1 &
wait $(jobs -p | grep -v "^$SMI$")
kill "$SMI"

"$PY" - "$R" "$OUT/composite_fps_$TAG.json" <<'PY'
import json, sys
run, out = sys.argv[1:3]
parts = [json.load(open(f"{run}/{n}.json")) for n in ("composite_main", "composite_pbr")]
d = parts[0]
d["rows"] = parts[0]["rows"] + parts[1]["rows"]
json.dump(d, open(out, "w"), indent=1)
PY
"$PY" -m integrations.drone_mujoco.splat.rl_budget table --learner "$OUT/rl_learner_$TAG.json" \
  --composite "$OUT/composite_fps_$TAG.json" "$OUT/composite_fps_${B}_$TAG.json" \
  --mujofil "$REPO/integrations/mujofil/results/course_fps_$TAG.json" --out "$OUT/vision_rl_budget_$TAG.json" \
  | tee "$R/budget.log"
"$PY" -m integrations.drone_mujoco.splat.collect_results util --util "$R/gpu_util.csv" --job "$JOB" \
  --out "$OUT/bench_job_$TAG.json"
echo "done in $(( $(date +%s) - t0 )) s"
