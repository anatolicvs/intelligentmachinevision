#!/bin/bash
#SBATCH --time=0-05:00:00
#SBATCH --nodes=1
# imv-gpu: rtx  # full graphics: the lesson data renders with mujoco.Renderer (EGL); uses all GPUs and cores of the node
#SBATCH --job-name=drone_splat_perception
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Stage 3 of the splat lesson (integrations/drone_mujoco/splat/README.md, section 8): does a splat background help
# on an unseen scene? Needs the splats of part 1 (slurms/drone_splat_train.sh) and the perception venv
# (integrations/drone_mujoco/perception/install_env.sh).
#
# Why an L40S: the lesson data renders the course with mujoco.Renderer (two 4096 x 4096 shadow maps). On an H200
# (2 graphics TPCs) 24 workers did not finish one 16,000-image split in 40 min. The class rtx also matches RTX PRO
# 6000 Blackwell nodes, where torch 2.4.1+cu124 of the mujofil venv has no kernels, so pin the L40S. Submit from the repository root:
#
#   tools/submit.sh --constraint=L40S slurms/drone_splat_perception.sh
#
# All files of the run go to a new folder, $IMV_DATA/drone_splat/perception/job_<id>: no file of an earlier run
# is used.
#
# Stage A: data.
#   GPU 0  splat banks, then the hybrid composites (gsplat + MuJoCo Warp, CUDA)
#   EGL    lesson data, one part per GPU at the same time: sky (GPU 1), procedural (GPU 2), and after the banks
#          splat_garden (GPU 3) and sky_room (GPU 0); 24 workers each
# Stage B: calibration. GPU g runs 1, 4, 8 or 12 short trainings (1000 steps) at the same time. The job keeps the
#   largest count whose total steps/s is 5 % higher and whose memory stays below 80 % (the owner's GPU rule).
# Stage C: G x P workers share the 4 conditions x 10 seeds, then the summary.
# $R/gpu_util.csv records the use and the memory of each GPU every 30 s.
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
S=${SPLAT_ROOT:-$IMV_DATA/drone_splat}
M=${MUJOFIL_ROOT:-$IMV_DATA/mujofil}
PY=$M/venv/bin/python
P=$IMV_DATA/drone_mujoco/perception
PPY=$P/venv/bin/python
A=${SCENE_A:-garden}
B=${SCENE_B:-room}
STEPS_TAG=${STEPS_TAG:-30k}
JOB=${SLURM_JOB_ID:-local}
R=$S/jobs/$JOB
E=${PERCEPTION_ROOT:-$S/perception/job_$JOB}
OUT=$REPO/integrations/drone_mujoco/splat/results
mkdir -p "$R" "$E" "$OUT"
export PYTHONNOUSERSITE=1 MUJOFIL_QUIET=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2
export WARP_CACHE_PATH=$M/warp_cache TORCH_HOME=$P/torch_home
unset PYTHONPATH
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv > "$R/gpus.csv"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$R/gpu_util.csv" &
SMI=$!
TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 | tr 'A-Z' 'a-z' | grep -oE 'h200|h100|a100|l40s|v100|a40' | head -1)
TAG=${TAG:-gpu}
G=$(nvidia-smi -L | wc -l)
RUNA=$S/runs/${A}_$STEPS_TAG
RUNB=$S/runs/${B}_$STEPS_TAG
SA=$S/data/m360/$A
SB=$S/data/m360/$B
t0=$(date +%s)
if ! "$PY" -c "import torch; assert (torch.ones(1, device='cuda') + 1).item() == 2" > "$R/preflight.log" 2>&1; then
  echo "the mujofil venv cannot run CUDA kernels on $(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)"
  cat "$R/preflight.log"; kill "$SMI"; exit 1
fi
egl() { "$PY" -m integrations.mujofil.egl_devices --gpu "$1" 2>/dev/null || echo "$1"; }  # EGL index of a GPU
gpu() { echo $(( $1 % G )); }
pdata() { CUDA_VISIBLE_DEVICES=0 "$PY" -m integrations.drone_mujoco.splat.perception_data "$@"; }
lesson() {  # GPU, part
  CUDA_VISIBLE_DEVICES=$1 MUJOCO_EGL_DEVICE_ID=$(egl "$1") "$PPY" -m integrations.drone_mujoco.splat.perception_exp \
    data --root "$E" --workers 24 --parts "$2"
}

# ---------------------------------------------------------------- stage A
(
  if pdata bank --run "$RUNA" --scene "$SA" --split train --n 4000 --seed 5 --out "$E/bank_garden.npy" &&
     pdata bank --run "$RUNB" --scene "$SB" --split all --n 2000 --seed 6 --out "$E/bank_room.npy"; then
    touch "$R/banks.done"
  else
    touch "$R/banks.failed"; exit 1
  fi
  pdata hybrid --run "$RUNA" --scene "$SA" --split train --n 16000 --seed 1 --out "$E/hybrid_garden_train.npz" &&
  pdata hybrid --run "$RUNA" --scene "$SA" --split train --n 1000 --seed 2 --out "$E/hybrid_garden_val.npz" &&
  pdata hybrid --run "$RUNA" --scene "$SA" --split test --n 4000 --seed 3 --out "$E/hybrid_garden_test.npz" &&
  pdata hybrid --run "$RUNB" --scene "$SB" --split all --n 4000 --seed 4 --out "$E/hybrid_room_test.npz"
) > "$R/splat_data.log" 2>&1 &
lesson "$(gpu 1)" sky > "$R/data_sky.log" 2>&1 &
lesson "$(gpu 2)" procedural > "$R/data_procedural.log" 2>&1 &
(
  while [[ ! -f $R/banks.done && ! -f $R/banks.failed ]]; do sleep 10; done
  [[ -f $R/banks.done ]] || exit 1
  lesson "$(gpu 3)" splat_garden > "$R/data_splat_garden.log" 2>&1 &
  lesson 0 sky_room > "$R/data_sky_room.log" 2>&1 &
  wait
) &
wait $(jobs -p | grep -v "^$SMI$")
echo "stage A done after $(( $(date +%s) - t0 )) s"
grep -h "\[bank\]\|\[hybrid\]\|\[data\]" "$R"/splat_data.log "$R"/data_*.log
missing=0
for f in bank_garden.npy bank_room.npy hybrid_garden_train.npz hybrid_garden_val.npz hybrid_garden_test.npz \
         hybrid_room_test.npz data/train_16000_sky.npz data/train_16000_procedural.npz \
         data/train_16000_splat_garden.npz data/test_iid_2000_splat_room.npz; do
  [[ -s $E/$f ]] || { echo "missing: $E/$f"; missing=1; }
done
if ((missing)); then kill "$SMI"; exit 1; fi

# ---------------------------------------------------------------- stage B
LEVELS=(1 4 8 12)
for ((g = 0; g < G && g < ${#LEVELS[@]}; g++)); do
  "$PPY" -m integrations.drone_mujoco.splat.perception_exp calibrate --root "$E" --k "${LEVELS[g]}" --gpu "$g" \
    --steps 1000 --out "$R/calib_k${LEVELS[g]}.json" > "$R/calib_$g.log" 2>&1 &
done
wait $(jobs -p | grep -v "^$SMI$")
P=$("$PPY" -m integrations.drone_mujoco.splat.perception_exp choose --root "$E" --files "$R"/calib_k*.json)
P=${P:-1}
"$PY" - "$R" "$OUT/perception_calib_$TAG.json" "$P" <<'PY'
import glob, json, sys
run, out, p = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = sorted((json.load(open(f)) for f in glob.glob(f"{run}/calib_k*.json")), key=lambda r: r["processes"])
json.dump({"what": "concurrent short trainings (1000 steps) of the corner network on one GPU each",
           "chosen_processes_per_gpu": p, "rows": rows}, open(out, "w"), indent=1)
PY
echo "stage B: $P processes per GPU, $((G * P)) shards, after $(( $(date +%s) - t0 )) s"

# ---------------------------------------------------------------- stage C
for ((g = 0; g < G; g++)); do
  for ((j = 0; j < P; j++)); do
    CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$(egl $g) "$PPY" -m integrations.drone_mujoco.splat.perception_exp worker \
      --root "$E" --shard $((g * P + j)) --nshards $((G * P)) > "$R/train_${g}_$j.log" 2>&1 &
  done
done
wait $(jobs -p | grep -v "^$SMI$")
kill "$SMI"
"$PPY" -m integrations.drone_mujoco.splat.perception_exp summary --root "$E" --out "$OUT/perception_splat_$TAG.json" \
  | tee "$R/summary.log"
"$PY" -m integrations.drone_mujoco.splat.collect_results util --util "$R/gpu_util.csv" --job "$JOB" \
  --out "$OUT/perception_job_$TAG.json"
echo "done in $(( $(date +%s) - t0 )) s"
