#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0, 8.9 or 9.0 (the build targets of the ViPE extension). Uses all GPUs and cores
#SBATCH --job-name=vipe_drone
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Task 11 of the ViPE lesson (integrations/vipe/README.md): the real ViPE on X2 front-camera videos with exact
# MuJoCo ground truth. Submit from the repository root:
#
#   tools/submit.sh slurms/vipe_drone.sh
#   tools/submit.sh --export=ALL,STAGES="eval" slurms/vipe_drone.sh          # some stages only
#
# Stages (STAGES, default "render vipe eval"):
#   render  the videos with ground truth (integrations/vipe/drone/render.py), on the cores, EGL; skipped when
#           OUT/videos/flights.json exists
#   vipe    every video in the settings dense, fixedK and gtK (integrations/vipe/drone/run_vipe.py): one process
#           for each GPU first to measure the GPU memory of one run, then as many processes on each GPU as fill
#           70 % of its memory. The CPU stage "lesson" runs next to it on the free cores
#   eval    errors against the ground truth, summary into integrations/vipe/results/drone_vipe.json
#
# Variables:
#   VIPE      upstream environment of slurms/vipe_upstream.sh. Default $IMV_DATA/vipe
#   DRONE_PY  Python of the drone lesson environment. Default $IMV_DATA/drone_mujoco/venv/bin/python
#   POLICY    PPO checkpoint of the drone lesson. Default $IMV_DATA/drone_mujoco/runs/26187208/AB_s0/final.pt
#   OUT       data folder. Default $IMV_DATA/vipe_drone
#   SEEDS     flights for each motion. Default 16
#   PER_GPU   ViPE processes on each GPU, or auto. Default auto
# Outputs: OUT/videos/, OUT/vipe/<video>/<setting>/ (upstream folders, run.json, run.log), OUT/vipe/_timeline.jsonl,
#          OUT/eval/, OUT/jobs/<job id>/nvidia_smi.csv, integrations/vipe/results/drone_vipe.json.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"

VIPE=${VIPE:-$IMV_DATA/vipe}
VPY=${VPY:-$VIPE/venv/bin/python}
DRONE_PY=${DRONE_PY:-$IMV_DATA/drone_mujoco/venv/bin/python}
POLICY=${POLICY:-$IMV_DATA/drone_mujoco/runs/26187208/AB_s0/final.pt}
OUT=${OUT:-$IMV_DATA/vipe_drone}
SEEDS=${SEEDS:-16}
PER_GPU=${PER_GPU:-auto}
STAGES=${STAGES:-render vipe eval}
JOB=${SLURM_JOB_ID:-local}
J=$OUT/jobs/$JOB
mkdir -p "$J" "$OUT/vipe" "$OUT/eval" || exit 1
export TORCH_HOME=$VIPE/torch_home HF_HOME=$VIPE/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH=$REPO
NCPU=$(nproc)
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
echo "[vipe_drone] job $JOB, $NGPU GPUs, $NCPU cores, stages: $STAGES"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee "$J/gpu.txt"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$J/nvidia_smi.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
T0=$(date +%s)

# Seconds left in this job, minus a margin for the eval stage.
left_s() {
  local l d=0 h=0 m=0 s=0
  l=$(squeue -h -j "$JOB" -o %L 2>/dev/null || echo "")
  if [[ $l == *-* ]]; then d=${l%%-*}; l=${l#*-}; fi
  IFS=: read -r -a p <<< "$l"
  case ${#p[@]} in
    3) h=${p[0]}; m=${p[1]}; s=${p[2]} ;;
    2) m=${p[0]}; s=${p[1]} ;;
    *) echo 999999; return ;;
  esac
  echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s - 1500 ))
}

if [[ " $STAGES " == *" render "* && ! -s $OUT/videos/flights.json ]]; then
  echo "[render] start $(date)"
  env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH="$REPO" MUJOCO_GL=egl "$DRONE_PY" -m integrations.vipe.drone.render \
    --out "$OUT/videos" --seeds "$SEEDS" --policy "$POLICY" --workers $(( NCPU > 8 ? NCPU - 4 : 4 )) \
    || { echo "[render] failed"; exit 1; }
  echo "[render] done after $(( $(date +%s) - T0 )) s"
fi

LESSON=""
if [[ " $STAGES " == *" eval "* ]]; then
  # The lesson BA and the feature tracks need no GPU: run them on the cores next to the ViPE stage.
  "$VPY" -m integrations.vipe.drone.evaluate lesson --videos "$OUT/videos" --out "$OUT/eval" \
    --workers $(( NCPU / 4 > 4 ? NCPU / 4 : 4 )) > "$J/lesson.log" 2>&1 &
  LESSON=$!
fi

if [[ " $STAGES " == *" vipe "* ]]; then
  echo "[vipe] start $(date), $(left_s) s for new runs"
  "$VPY" -m integrations.vipe.drone.run_vipe --vipe-src "$VIPE/src" --videos "$OUT/videos" --out "$OUT/vipe" \
    --per-gpu "$PER_GPU" --max-seconds "$(left_s)" || echo "[vipe] some runs failed or were left"
  cp "$OUT/vipe/_runner_$JOB.json" "$J/" 2>/dev/null
  echo "[vipe] done after $(( $(date +%s) - T0 )) s"
fi

if [[ -n $LESSON ]]; then
  wait "$LESSON" || echo "[lesson] failed, see $J/lesson.log"
  tail -3 "$J/lesson.log"
fi

if [[ " $STAGES " == *" eval "* ]]; then
  echo "[eval] start $(date)"
  "$VPY" -m integrations.vipe.drone.evaluate vipe --videos "$OUT/videos" --runs "$OUT/vipe" --out "$OUT/eval" \
    --workers $(( NCPU > 8 ? NCPU - 4 : 4 )) || echo "[eval] failed"
  "$VPY" -m integrations.vipe.drone.evaluate summary --videos "$OUT/videos" --runs "$OUT/vipe" --out "$OUT/eval" \
    --gpu-log "$J/nvidia_smi.csv" --result integrations/vipe/results/drone_vipe.json || echo "[summary] failed"
fi

kill $SMI 2>/dev/null
"$VPY" - "$J/nvidia_smi.csv" <<'EOF'
import csv, sys, collections
util, mem = collections.defaultdict(list), collections.defaultdict(list)
with open(sys.argv[1]) as f:
    for row in csv.reader(f):
        if len(row) < 5 or not row[1].strip().isdigit():
            continue
        util[int(row[1])].append(float(row[2].split()[0]))
        mem[int(row[1])].append(float(row[3].split()[0]) / float(row[4].split()[0]))
for g in sorted(util):
    print(f"[gpu] GPU {g}: mean utilization {sum(util[g]) / len(util[g]):.1f} %, mean memory "
          f"{100 * sum(mem[g]) / len(mem[g]):.1f} %, peak memory {100 * max(mem[g]):.1f} % ({len(util[g])} samples)")
EOF
echo "[vipe_drone] wall time $(( $(date +%s) - T0 )) s"
