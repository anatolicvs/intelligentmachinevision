#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# GPU: any GPU with CUDA 12 (torch 2.4.1+cu124); SAPIEN needs the Vulkan driver of the node. Uses all GPUs of the node
#SBATCH --job-name=robosplat_upstream
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=96
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# RoboSplat as released (third_party/RoboSplat, commit 372c9c7): generate_demo.py on small grids with the Inria
# rasterizer and with gsplat, image difference and speed. Code: imitation_learning/robosplat/upstream/check.py.
# Submit from the repository root (install once: bash imitation_learning/robosplat/upstream/install.sh):
#
#   sbatch slurms/robosplat_upstream.sh
#
# The job gets the whole node. Phase A: the render comparison runs alone on GPU 0; the ten generate runs
# (2 rasterizers x 5 augmentation settings) share the other GPUs, several processes on each. Phase C measures the
# throughput of each rasterizer with P = 2, 8, 16 and 32 processes on every GPU (P is capped at cores / GPUs), with GPU
# memory and use sampled every 2 s. $W/gpu_util.csv records each GPU every 30 s for the whole job.
#
# Settings: ROBOSPLAT_ROOT (default $IMV_DATA/robosplat).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
R=${ROBOSPLAT_ROOT:-$IMV_DATA/robosplat}
PY=$R/venv/bin/python
CHECK=$REPO/imitation_learning/robosplat/upstream/check.py
W=$R/upstream_runs/${SLURM_JOB_ID:-manual}
OUT=$REPO/imitation_learning/robosplat/results/upstream_check.json
mkdir -p "$W" || exit 1
# nproc obeys OMP_NUM_THREADS: count the cores before the export (jobs 26188090 and 26188177 saw 2 of 128).
NC=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
unset PYTHONPATH
step() { echo "[robosplat_upstream] $(date +%H:%M:%S) $*"; }
NG=$(nvidia-smi -L | wc -l)
step "job ${SLURM_JOB_ID:-manual} node $(hostname) gpus $NG cores $NC work $W"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv -l 30 > "$W/gpu_util.csv" &
SMI=$!
cd "$R/src" || exit 1
T0=$(date +%s)

# Phase A: render comparison alone on GPU 0; generate runs on the other GPUs (on GPU 0 too if it is the only one).
CUDA_VISIBLE_DEVICES=0 $PY "$CHECK" render --work "$W" --reps 200 > "$W/render.log" 2>&1 &&
  CUDA_VISIBLE_DEVICES=0 $PY "$CHECK" batch --work "$W" --reps 200 >> "$W/render.log" 2>&1 &
i=0
for aug in none lighting appearance camera all; do
  grid='[2, 2]'; [[ $aug == none ]] && grid='[3, 3]'
  for ras in inria gsplat; do
    if ((NG > 1)); then g=$((1 + i % (NG - 1))); else g=0; fi
    CUDA_VISIBLE_DEVICES=$g $PY "$CHECK" generate --rasterizer $ras --aug $aug --grid "$grid" --work "$W" \
      > "$W/gen_${ras}_${aug}.log" 2>&1 &
    i=$((i + 1))
  done
done
wait $(jobs -p | grep -v "^$SMI$") 2>/dev/null
step "phase A done after $(( $(date +%s) - T0 )) s"

# Phase B: frame-by-frame comparison of the saved demonstrations.
$PY "$CHECK" compare --work "$W" > "$W/compare.log" 2>&1
step "phase B done"

# Phase C: throughput for P processes on each GPU, the same grid, first Inria then gsplat.
PMAX=$(( NC / NG ))
for P in 2 8 16 32; do
  ((P > PMAX)) && continue
  for ras in inria gsplat; do
    tag="${ras}_p${P}"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -lms 2000 \
      > "$W/smi_thr_$tag.csv" &
    SMI2=$!
    t=$(date +%s.%N)
    pids=()
    for ((g = 0; g < NG; g++)); do
      for ((k = 0; k < P; k++)); do
        CUDA_VISIBLE_DEVICES=$g $PY "$CHECK" generate --rasterizer $ras --aug none --grid '[4, 4]' \
          --tag "thr_${tag}_${g}_${k}" --work "$W" > "$W/thr_${tag}_${g}_${k}.log" 2>&1 &
        pids+=($!)
      done
    done
    wait "${pids[@]}"
    t1=$(date +%s.%N)
    kill $SMI2 2>/dev/null
    python3 - "$W" "$tag" "$ras" "$P" "$t" "$t1" "$NG" <<'PYEOF'
import collections, json, pathlib, sys
w, tag, ras, P, t0, t1, ng = (pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]),
                              float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7]))
n = sum(len(list(p.glob("*.h5"))) for p in w.glob(f"gen_thr_{tag}_*"))
util, mem, tot = collections.defaultdict(list), collections.defaultdict(list), {}
for line in open(w / f"smi_thr_{tag}.csv"):
    f = [x.strip() for x in line.split(",")]
    if len(f) == 4 and f[0].isdigit():
        util[f[0]].append(float(f[1])); mem[f[0]].append(float(f[2])); tot[f[0]] = float(f[3])
res = {"rasterizer": ras, "processes_per_gpu": P, "gpus": ng, "demos": n, "wall_s": t1 - t0,
       "demos_per_s": n / (t1 - t0), "s_per_demo": (t1 - t0) / max(1, n),
       "mean_util_percent": {g: round(sum(v) / len(v), 1) for g, v in sorted(util.items())},
       "max_mem_mib": {g: max(v) for g, v in sorted(mem.items())}, "total_mem_mib": tot}
(w / "parts").mkdir(exist_ok=True)
(w / "parts" / f"throughput_{tag}.json").write_text(json.dumps(res, indent=1))
print(res)
PYEOF
  done
done
step "phase C done"

kill $SMI 2>/dev/null
python3 - "$W" <<'EOF'
import collections, csv, json, pathlib, sys
w = pathlib.Path(sys.argv[1])
u = collections.defaultdict(list)
for row in csv.reader(open(w / "gpu_util.csv")):
    if row and row[0].strip().isdigit():
        u[row[0].strip()].append(float(row[2].strip().split()[0]))
res = {"samples_every_s": 30, "mean_util_percent": {k: round(sum(v) / len(v), 1) for k, v in sorted(u.items())}}
(w / "parts" / "gpu_util.json").write_text(json.dumps(res, indent=1))
print("[robosplat_upstream] mean GPU utilization:", res["mean_util_percent"])
EOF
$PY "$CHECK" collect --work "$W" --out "$OUT" > "$W/collect.log" 2>&1
step "done after $(( $(date +%s) - T0 )) s; result $OUT"
