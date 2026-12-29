#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200). Uses all GPUs and cores of the node
#SBATCH --job-name=robosplat
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=96
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The RoboSplat lesson on the SO-101 in MuJoCo (imitation_learning/robosplat/README.md), from captures to results.
# Submit from the repository root, after both environments exist (README, section "Run it"):
#
#   sbatch slurms/robosplat.sh
#
# Stages (a marker file in $R/markers/ skips a finished stage when the job runs again):
#   1 world      expert source demonstration, multi-view captures                          CPU
#   2 data       expert demonstrations || generated plans (CPU)  ||  splat of scene and cube (GPUs)
#   3 images     splat images of the generated demonstrations, sharded over all GPUs;
#                splat-to-MuJoCo gap; expert reference episodes (CPU) at the same time
#   4 train      36 policies, several processes on each GPU (slots from the GPU memory)
#   5 evaluate   closed loop in MuJoCo over the cores (EGL on all GPUs) || headlight ablation of the gap (GPUs)
#   6 report     results/results.json and results/results.md
# Settings: ROBOSPLAT_ROOT (default $IMV_DATA/robosplat), PLAYGROUND_PY (python of the MuJoCo Playground
# environment of vla/nemotron_vla, default $IMV_DATA/nemotron_vla/playground_src/.venv/bin/python).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export ROBOSPLAT_ROOT=${ROBOSPLAT_ROOT:-$IMV_DATA/robosplat}
R=$ROBOSPLAT_ROOT
PG=${PLAYGROUND_PY:-$IMV_DATA/nemotron_vla/playground_src/.venv/bin/python}
PL=$R/venv_lesson/bin/python
W=$R/jobs/${SLURM_JOB_ID:-manual}
mkdir -p "$W" "$R/markers" || exit 1
export PYTHONNOUSERSITE=1 TORCH_HOME=$R/torch_home MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
unset PYTHONPATH
cd "$REPO" || exit 1
NG=$(nvidia-smi -L | wc -l)
NC=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)  # nproc obeys OMP_NUM_THREADS
WK=$((NC > 8 ? NC - 4 : NC))
log() { echo "[robosplat] $(date +%H:%M:%S) $*"; }
mj() { $PG -m "imitation_learning.robosplat.$1" "${@:2}"; }
gp() { $PL -m "imitation_learning.robosplat.$1" "${@:2}"; }
done_() { touch "$R/markers/$1"; echo "{\"stage\": \"$1\", \"end\": $(date +%s), \"seconds\": $(($(date +%s) - $2))}" >> "$W/stages.jsonl"; }
have() { [[ -f $R/markers/$1 ]]; }
g1=$((NG > 1 ? 1 : 0))
log "job ${SLURM_JOB_ID:-manual} gpus $NG cores $NC workers $WK root $R"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 30 \
  > "$W/gpu_util.csv" &
SMI=$!
T0=$(date +%s)

# 1 world -----------------------------------------------------------------------------------------------------------
if ! have world; then
  t=$(date +%s)
  mj collect meta && mj collect source && mj collect capture || { log "stage world failed"; exit 1; }
  done_ world "$t"
fi

# 2 data ------------------------------------------------------------------------------------------------------------
if ! have data; then
  t=$(date +%s)
  mj collect real --n 440 --workers $((WK / 2)) > "$W/real.log" 2>&1 &
  a=$!
  mj generate plan --workers $((WK / 2)) > "$W/plan.log" 2>&1 &
  b=$!
  CUDA_VISIBLE_DEVICES=0 gp splat train --what scene --steps 15000 --batch 16 > "$W/splat_scene.log" 2>&1 &
  c=$!
  CUDA_VISIBLE_DEVICES=$g1 gp splat train --what cube --steps 8000 --batch 16 > "$W/splat_cube.log" 2>&1 &
  d=$!
  ok=0
  for p in $a $b $c $d; do wait "$p" || ok=1; done
  tail -n 1 "$W/real.log" "$W/plan.log" "$W/splat_scene.log" "$W/splat_cube.log"
  ((ok == 0)) || { log "stage data failed"; exit 1; }
  done_ data "$t"
fi

# 3 images ----------------------------------------------------------------------------------------------------------
if ! have images; then
  t=$(date +%s)
  mj evaluate run --expert --workers 16 > "$W/expert.log" 2>&1 &
  e=$!
  pids=()
  for v in pose full; do
    for ((g = 0; g < NG; g++)); do
      CUDA_VISIBLE_DEVICES=$g gp render demos --variant $v --shard $g --shards "$NG" > "$W/render_${v}_$g.log" 2>&1 &
      pids+=($!)
    done
  done
  ok=0
  for p in "${pids[@]}"; do wait "$p" || ok=1; done
  CUDA_VISIBLE_DEVICES=0 gp render gap --real 20 > "$W/gap.log" 2>&1 || ok=1
  gp render figure > "$W/figure.log" 2>&1 || ok=1
  mj evaluate figure >> "$W/figure.log" 2>&1 || ok=1
  wait $e || ok=1
  tail -n 1 "$W"/render_*.log "$W/gap.log" "$W/expert.log"
  ((ok == 0)) || { log "stage images failed"; exit 1; }
  done_ images "$t"
fi

# 4 train -----------------------------------------------------------------------------------------------------------
if ! have train; then
  t=$(date +%s)
  # Before: one process alone on GPU 0 (throughput and memory); after: as many processes as fit in 75 % of memory.
  CUDA_VISIBLE_DEVICES=0 gp train --source gen_full --n 400 --steps 500 --out "$W/calib_alone" > "$W/calib.log" 2>&1
  MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)
  PER=$($PL -c "import json; m = json.load(open('$W/calib_alone/train.json')); print(int(m['max_mem_gib'] * 1024 + 1500))")
  SLOTS=$((MEM * 3 / 4 / PER))
  CPU_SLOTS=$((WK / NG))
  ((SLOTS > CPU_SLOTS)) && SLOTS=$CPU_SLOTS
  ((SLOTS < 1)) && SLOTS=1
  log "train: $MEM MiB per GPU, about $PER MiB per process, $SLOTS processes per GPU"
  : > "$W/train_cmds.txt"
  for s in 0 1 2; do
    for src in gen_full real gen_pose real_2d mix; do
      [[ -f $R/runs/${src}_n200_s$s/policy.pt ]] || echo "$PL -m imitation_learning.robosplat.train --source $src --n 200 --seed $s" >> "$W/train_cmds.txt"
    done
    [[ -f $R/runs/one_2d_n1_s$s/policy.pt ]] || echo "$PL -m imitation_learning.robosplat.train --source one_2d --n 1 --seed $s" >> "$W/train_cmds.txt"
    for n in 400 100 25; do
      for src in gen_full real; do
        [[ -f $R/runs/${src}_n${n}_s$s/policy.pt ]] || echo "$PL -m imitation_learning.robosplat.train --source $src --n $n --seed $s" >> "$W/train_cmds.txt"
      done
    done
  done
  t4=$(date +%s)
  gp launch --gpus "$NG" --slots "$SLOTS" --logs "$W/train_logs" "$W/train_cmds.txt" || { log "stage train failed"; exit 1; }
  echo "{\"slots\": $SLOTS, \"gpus\": $NG, \"commands\": $(wc -l < "$W/train_cmds.txt"), \"wall_s\": $(($(date +%s) - t4)), \"mem_total_mib\": $MEM}" > "$W/train_stage.json"
  done_ train "$t"
fi

# 5 evaluate || headlight ablation ----------------------------------------------------------------------------------
if ! have evaluate; then
  t=$(date +%s)
  (
    export ROBOSPLAT_ROOT=$R/ablation_headlight ROBOSPLAT_HEADLIGHT=1
    mkdir -p "$ROBOSPLAT_ROOT"
    mj collect meta && mj collect source && mj collect capture && mj collect real --n 24 --workers 8 &&
      { CUDA_VISIBLE_DEVICES=$((NG > 2 ? 2 : 0)) gp splat train --what scene --steps 15000 --batch 16 &
        CUDA_VISIBLE_DEVICES=$((NG > 3 ? 3 : g1)) gp splat train --what cube --steps 8000 --batch 16; wait; } &&
      CUDA_VISIBLE_DEVICES=$((NG > 2 ? 2 : 0)) gp render gap --real 20
  ) > "$W/ablation_headlight.log" 2>&1 &
  abl=$!
  main=()
  scal=()
  for d in "$R"/runs/*_n*_s*; do
    case $(basename "$d") in
      *_n200_s* | one_2d_n1_s*) main+=("$d") ;;
      *) scal+=("$d") ;;
    esac
  done
  mj evaluate run --runs "${main[@]}" --workers "$WK" > "$W/eval_main.log" 2>&1 &&
    mj evaluate run --runs "${scal[@]}" --axes pose --workers "$WK" > "$W/eval_scaling.log" 2>&1 ||
    { log "stage evaluate failed"; exit 1; }
  wait $abl || log "headlight ablation failed (see $W/ablation_headlight.log)"
  tail -n 1 "$W/eval_main.log" "$W/eval_scaling.log" "$W/ablation_headlight.log"
  done_ evaluate "$t"
fi

# 6 report ----------------------------------------------------------------------------------------------------------
kill $SMI 2>/dev/null
$PL - "$W" <<'PYEOF'
import collections, json, pathlib, sys
w = pathlib.Path(sys.argv[1])
u, m, tot, name = collections.defaultdict(list), collections.defaultdict(list), {}, {}
for line in open(w / "gpu_util.csv"):
    f = [x.strip() for x in line.split(",")]
    if len(f) == 5 and f[0].isdigit():
        name[f[0]] = f[1]; u[f[0]].append(float(f[2])); m[f[0]].append(float(f[3])); tot[f[0]] = float(f[4])
res = {"samples_every_s": 30, "gpu": name, "mean_util_percent": {k: round(sum(v) / len(v), 1) for k, v in u.items()},
       "mean_mem_mib": {k: round(sum(v) / len(v)) for k, v in m.items()}, "max_mem_mib": {k: max(v) for k, v in m.items()},
       "total_mem_mib": tot,
       "stages": [json.loads(l) for l in open(w / "stages.jsonl")] if (w / "stages.jsonl").exists() else []}
(w / "gpu_util.json").write_text(json.dumps(res, indent=1))
print("[robosplat] mean GPU use per GPU:", res["mean_util_percent"], "max memory MiB:", res["max_mem_mib"])
PYEOF
gp report > "$W/report.log" 2>&1 && cat "$W/report.log"
log "done after $(($(date +%s) - T0)) s; work folder $W"
