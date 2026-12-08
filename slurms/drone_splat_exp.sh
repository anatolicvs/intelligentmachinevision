#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# imv-gpu: default  # any GPU of the class; uses all GPUs and cores of the node
#SBATCH --job-name=drone_splat_exp
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Part 2 of the splat lesson (integrations/drone_mujoco/splat/README.md): composite speed and pixel-RL budget on a
# GPU for CUDA work (H200). Needs the splats of part 1 (slurms/drone_splat_train.sh). Submit from the repository root:
#
#   tools/submit.sh slurms/drone_splat_exp.sh
#
# At the same time:
#   GPU 0  composite benchmark with the mujofil foreground (mujofil renders on the first EGL device only:
#          integrations/mujofil/README.md)
#   GPU 1  composite benchmark: plain, splat, hybrid
#   GPU 2  composite benchmark on scene B (fewer Gaussians): splat, hybrid
#   GPU 3  learner throughput of pixel PPO
# Then the budget table. The perception experiment (section 8) runs in slurms/drone_splat_perception.sh on a GPU with
# full graphics: its lesson data renders with mujoco.Renderer.
# $R/gpu_util.csv records the use and the memory of each GPU every 30 s.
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
TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 | tr 'A-Z' 'a-z' | grep -oE 'h200|h100|a100|l40s|v100|a40' | head -1)
TAG=${TAG:-gpu}
RUNA=$S/runs/${A}_$STEPS_TAG
RUNB=$S/runs/${B}_$STEPS_TAG
SA=$S/data/m360/$A
SB=$S/data/m360/$B
NS=${NS:-1 16 64 256 1024 4096}  # world counts of the composite benchmark; 4096 fills the GPU memory
t0=$(date +%s)

CUDA_VISIBLE_DEVICES=0 "$PY" -m integrations.drone_mujoco.splat.bench_composite --modes hybrid_pbr \
  --n $NS --run "$RUNA" --scene "$SA" --out "$R/composite_pbr.json" > "$R/gpu0.log" 2>&1 &
G0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -m integrations.drone_mujoco.splat.bench_composite --modes plain splat hybrid \
  --n $NS --run "$RUNA" --scene "$SA" --out "$R/composite_main.json" > "$R/gpu1.log" 2>&1 &
G1=$!
CUDA_VISIBLE_DEVICES=2 "$PY" -m integrations.drone_mujoco.splat.bench_composite --modes splat hybrid \
  --n $NS --run "$RUNB" --scene "$SB" --out "$OUT/composite_fps_${B}_$TAG.json" > "$R/gpu2.log" 2>&1 &
G2=$!
CUDA_VISIBLE_DEVICES=3 "$PY" -m integrations.drone_mujoco.splat.rl_budget learner \
  --out "$OUT/rl_learner_$TAG.json" > "$R/gpu3.log" 2>&1 &
G3=$!
wait $G0 $G1 $G2 $G3
echo "benchmarks done after $(( $(date +%s) - t0 )) s"

"$PY" - "$R" "$OUT/composite_fps_$TAG.json" <<'PY'
import json, sys
run, out = sys.argv[1:3]
parts = [json.load(open(f"{run}/{n}.json")) for n in ("composite_main", "composite_pbr")]
d = parts[0]
d["rows"] = parts[0]["rows"] + parts[1]["rows"]
json.dump(d, open(out, "w"), indent=1)
PY
"$PY" -m integrations.drone_mujoco.splat.rl_budget table --learner "$OUT/rl_learner_$TAG.json" \
  --composite "$OUT/composite_fps_$TAG.json" "$OUT/composite_fps_${B}_$TAG.json" --mujofil "$REPO/integrations/mujofil/results/course_fps_$TAG.json" \
  --out "$OUT/vision_rl_budget_$TAG.json" > "$R/budget.log" 2>&1

kill "$SMI"
"$PY" -m integrations.drone_mujoco.splat.collect_results util --util "$R/gpu_util.csv" --job "$JOB" \
  --out "$OUT/exp_job_$TAG.json"
echo "done in $(( $(date +%s) - t0 )) s"
