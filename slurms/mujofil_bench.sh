#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
# imv-gpu: default  # any GPU of the class; the lesson compares an H200 node and an L40S node. Uses all GPUs of the node
#SBATCH --job-name=mujofil_bench
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The mujofil lesson (integrations/mujofil/README.md): upstream checks and the X2 course benchmark.
# Submit from the repository root (install first: bash integrations/mujofil/install.sh):
#
#   tools/submit.sh slurms/mujofil_bench.sh                          # the GPU class of the site file
#   tools/submit.sh --constraint=L40S slurms/mujofil_bench.sh        # another GPU type
#
# The job gets the whole node. Four groups run at the same time, one for each GPU:
#   GPU 0  upstream checks (doctor, minimal_render, test_layered, bench_vs_mjwarp, bench_rl), then mujofil GL
#          (presets train and eval), then mujofil on Vulkan
#   GPU 1  MuJoCo Warp raycaster (RGB, RGB + depth)
#   GPU 2  mujoco.Renderer
#   GPU 3  mujoco.Renderer in a pool of BENCH_POOL processes
# mujofil 0.2.6 renders on the first EGL device (native/renderer_gl.cpp openEglDisplay) and on the first Vulkan
# device; CUDA_VISIBLE_DEVICES does not move it. On another GPU the GL backend stops with "cudaGraphicsGLRegisterImage:
# invalid device ordinal". So all mujofil runs share GPU 0. mujoco.Renderer takes its EGL device from
# MUJOCO_EGL_DEVICE_ID, an index into the EGL device list, which can differ from the GPU list;
# integrations/mujofil/egl_devices.py matches both by PCI address, and bench() uses it ($R/egl_devices.json).
# $R/gpu_util.csv records the use of each GPU every 30 s.
#
# Settings: MUJOFIL_ROOT (default $IMV_DATA/mujofil), NS (world counts), RES (resolutions), STEPS.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
M=${MUJOFIL_ROOT:-$IMV_DATA/mujofil}
PY=$M/venv/bin/python
NS=${NS:-1 4 16 64 256 1024 2048}
RES=${RES:-128 256}
STEPS=${STEPS:-10}
JOB=${SLURM_JOB_ID:-local}
R=$M/runs/$JOB
OUT=$REPO/integrations/mujofil/results
mkdir -p "$R" "$OUT"
export PYTHONNOUSERSITE=1 MUJOFIL_QUIET=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WARP_CACHE_PATH=$M/warp_cache
unset PYTHONPATH

nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv | tee "$R/gpus.csv"
TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr 'A-Z' 'a-z' | grep -oE 'h200|h100|a100|l40s|rtx|a6000|v100' | head -1)
TAG=${TAG:-gpu}
echo "tag=$TAG job=$JOB node cores=$(nproc)"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv -l 30 > "$R/gpu_util.csv" &
SMI=$!
t0=$(date +%s)

egl() { "$PY" -m integrations.mujofil.egl_devices --gpu "$1" 2>/dev/null || echo "$1"; }
"$PY" -m integrations.mujofil.egl_devices > "$R/egl_devices.json" 2>/dev/null
bench() {  # GPU, name, renderers...
  local gpu=$1 name=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu MUJOCO_EGL_DEVICE_ID=$(egl "$gpu") "$PY" -m integrations.mujofil.bench_course --renderers "$@" \
    --res $RES --n $NS --steps "$STEPS" --out "$R/course_$name.json" > "$R/course_$name.log" 2>&1
}

(
  CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 "$PY" -m integrations.mujofil.upstream_check --src "$M/src" \
    --out "$OUT/upstream_$TAG.json" > "$R/upstream.log" 2>&1
  bench 0 mujofil mujofil_train mujofil_eval
  bench 0 vulkan mujofil_vulkan
) &
bench 1 raycast mjwarp mjwarp_rgbd &
bench 2 mujoco mujoco &
BENCH_POOL=${BENCH_POOL:-28} bench 3 pool mujoco_pool &
wait $(jobs -p | grep -v "^$SMI$")
kill $SMI 2>/dev/null

"$PY" - "$R" "$OUT/course_fps_$TAG.json" "$JOB" "$(( $(date +%s) - t0 ))" <<'PY'
import json, sys, glob, csv, collections
run, out, job, wall = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rows, system = [], None
for f in sorted(glob.glob(f"{run}/course_*.json")):
    d = json.load(open(f))
    system = system or d["system"]
    rows += d["rows"]
util = collections.defaultdict(list)
for r in csv.reader(open(f"{run}/gpu_util.csv")):
    if r and r[0].strip().isdigit():
        util[int(r[0])].append(float(r[1].split()[0]))
mean_util = {k: round(sum(v) / len(v), 1) for k, v in util.items()}
json.dump({"job": job, "wall_s": wall, "mean_gpu_util_pct": mean_util, "system": system, "rows": rows},
          open(out, "w"), indent=1)
print("wrote", out, "rows", len(rows), "util", mean_util)
PY
cat "$R"/course_*.log | grep -E "frames/s|FAILED" | sort
echo "done in $(( $(date +%s) - t0 )) s"
