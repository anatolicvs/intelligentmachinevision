#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# imv-gpu: default  # bfloat16 and 14B models: an Ampere or newer GPU with 80 GB or more; uses all GPUs of the node
#SBATCH --job-name=anyflow_repro
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# AnyFlow 2.0, Wan2.1 path (integrations/anyflow/README.md): the 4-step student against the teacher on the same
# prompts and seed, the CLIP quality proxy, then the construction-site clips with their manifest.
# Submit from the repository root:
#
#   tools/submit.sh --test-only slurms/anyflow_repro.sh                          # check the request, no job
#   tools/submit.sh --time=0-01:00:00 --export=ALL,SMOKE=1 slurms/anyflow_repro.sh   # pilot: 17 frames, 2 teacher steps
#   tools/submit.sh slurms/anyflow_repro.sh                                      # the run of the README
#
# Install once, on a machine with internet (the job runs with HF_HUB_OFFLINE=1):
#   bash integrations/anyflow/install_env.sh
#   bash integrations/anyflow/install_env.sh fetch
#
# Variables:
#   STAGES        default "tests repro clip site summary"
#                 tests:   pytest of integrations/anyflow/tests (CPU)
#                 repro:   reproduce.py, one prompt on each GPU at the same time (student runs, then the teacher)
#                 clip:    clip_score.py on GPU 0 for each video of repro, at the same time as site
#                 site:    site_clips.py generate, one shard on each GPU, SITE_BATCH clips in each call, then merge
#                 pilot:   batch-size pilot: GPU i generates the same PILOT_CLIPS clips with the i-th size of PILOT_BATCHES
#                 summary: summarize.py writes integrations/anyflow/results/repro_$RUN.json
#   PROMPTS       indices into third_party/AnyFlow/AnyFlow2.0/assets/validation/wan/eval_caption_t2v.json.
#                 Default "8 3 30 13": 8 is the prompt of demo.py; 3, 8 and 30 are the scenes of the three
#                 text-to-video examples of the AnyFlow 2.0 Space; 13 is a tractor scene.
#   SEED          default 1 (demo.py and the Space)
#   STUDENT_RUNS  student runs for each prompt; run 0 is the warm-up. Default 3
#   NUM_FRAMES    default 81 (demo.py)
#   TEACHER_STEPS default empty: the default of diffusers.WanPipeline (50)
#   SITE_SEEDS    default empty: the seeds of integrations/anyflow/site_prompts.json
#   SITE_BATCH    clips in one pipeline call of the site stage. Default 1
#   PILOT_BATCHES one batch size for each GPU. Default "1 4 8 12"
#   PILOT_CLIPS   clips for each batch size, from seeds PILOT_SEEDS. Default 24
#   PILOT_SEEDS   default "1 2 3" (30 clips to choose from)
#   SMI_PERIOD    seconds between two GPU and host samples. Default 5
#   SMOKE         1: NUM_FRAMES=17, STUDENT_RUNS=2, TEACHER_STEPS=2, SITE_SEEDS=1 (a path check, no result of the README)
#   RUN           name of the run. Default full, or smoke with SMOKE=1
#   ANYFLOW_HOME  default $IMV_DATA/anyflow
# Outputs:
#   $ANYFLOW_HOME/runs/${RUN}_<job>/run_p<NN>_s<SEED>.json, *.mp4, clip_scores.json, clip.log, gpu.csv, host.csv, gpu<i>.log
#   $ANYFLOW_HOME/runs/${RUN}_<job>/pilot_b<B>/<clip id>.mp4, <clip id>.json, oom_b<B>.json if the GPU memory ran out
#   $ANYFLOW_HOME/runs/${RUN}_<job>/pilot_logs/gpu.csv, host.csv (GPU i ran the i-th batch size)
#   $ANYFLOW_HOME/site_clips/$RUN/manifest.json, <clip id>.mp4, <clip id>.json, gpu.csv, host.csv
#   integrations/anyflow/results/repro_$RUN.json

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
ANYFLOW_HOME=${ANYFLOW_HOME:-$IMV_DATA/anyflow}
SMOKE=${SMOKE:-0}
if [[ $SMOKE == 1 ]]; then
  NUM_FRAMES=${NUM_FRAMES:-17} STUDENT_RUNS=${STUDENT_RUNS:-2} TEACHER_STEPS=${TEACHER_STEPS:-2} SITE_SEEDS=${SITE_SEEDS:-1}
  RUN=${RUN:-smoke}
fi
STAGES=${STAGES:-tests repro clip site summary}
PROMPTS=${PROMPTS:-8 3 30 13}
SEED=${SEED:-1}
STUDENT_RUNS=${STUDENT_RUNS:-3}
NUM_FRAMES=${NUM_FRAMES:-81}
TEACHER_STEPS=${TEACHER_STEPS:-}
SITE_SEEDS=${SITE_SEEDS:-}
SITE_BATCH=${SITE_BATCH:-1}
PILOT_BATCHES=${PILOT_BATCHES:-1 4 8 12}
PILOT_CLIPS=${PILOT_CLIPS:-24}
PILOT_SEEDS=${PILOT_SEEDS:-1 2 3}
SMI_PERIOD=${SMI_PERIOD:-5}
RUN=${RUN:-full}
JOB=${SLURM_JOB_ID:-local}
R=$ANYFLOW_HOME/runs/${RUN}_$JOB
SITE=$ANYFLOW_HOME/site_clips/$RUN
MODELS=$ANYFLOW_HOME/models
PY=$ANYFLOW_HOME/venv/bin/python
HERE=$REPO/integrations/anyflow
mkdir -p "$R" || exit 1
export HF_HOME=$ANYFLOW_HOME/hf_home HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
ANYFLOW_COMMIT=$(git -C "$REPO/third_party/AnyFlow" rev-parse HEAD) || exit 1
export ANYFLOW_COMMIT
NGPU=$(nvidia-smi -L | wc -l)
NCPU=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
# One process for each GPU: each gets an equal share of the CPUs of the job.
THREADS=$((NCPU / NGPU > 0 ? NCPU / NGPU : 1))
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
read -r -a PROMPT_LIST <<< "$PROMPTS"
echo "[anyflow] run $R, stages: $STAGES, GPUs: $NGPU, prompts: $PROMPTS, seed $SEED, frames $NUM_FRAMES," \
  "student runs $STUDENT_RUNS, teacher steps ${TEACHER_STEPS:-default}, code $ANYFLOW_COMMIT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sort | uniq -c

py() { env -u PYTHONPATH PYTHONNOUSERSITE=1 "$PY" "$@"; }
has() { [[ " $STAGES " == *" $1 "* ]]; }
SMI=
# Each stage logs the GPUs (gpu.csv) and the host (host.csv: epoch, 1-minute load, used and total RAM in GiB, CPUs).
host_log() {
  while :; do
    awk -v t="$(date +%s)" -v c="$NCPU" -v l="$(cut -d' ' -f1 /proc/loadavg)" \
      '/^MemTotal/{m=$2} /^MemAvailable/{a=$2} END{printf "%s,%s,%.1f,%.1f,%s\n", t, l, (m-a)/1048576, m/1048576, c}' /proc/meminfo
    sleep "$SMI_PERIOD"
  done
}
smi_start() {
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l "$SMI_PERIOD" > "$1/gpu.csv" & SMI=$!
  host_log > "$1/host.csv" & HOSTLOG=$!
}
smi_stop() { [[ -n $SMI ]] && kill "$SMI" "$HOSTLOG" 2>/dev/null; SMI=; HOSTLOG=; }
trap smi_stop EXIT
status=0

if has tests; then
  py -m pytest -q -p no:cacheprovider "$HERE/tests" || status=1
fi

if has repro; then
  t0=$SECONDS
  smi_start "$R"
  teacher_opt=()
  [[ -n $TEACHER_STEPS ]] && teacher_opt=(--teacher-steps "$TEACHER_STEPS")
  pids=()
  for ((g = 0; g < NGPU; g++)); do
    (
      for ((k = g; k < ${#PROMPT_LIST[@]}; k += NGPU)); do
        CUDA_VISIBLE_DEVICES=$g py "$HERE/reproduce.py" --models "$MODELS" --prompt-index "${PROMPT_LIST[k]}" --seed "$SEED" \
          --out "$R" --student-runs "$STUDENT_RUNS" --num-frames "$NUM_FRAMES" "${teacher_opt[@]}" || exit 1
      done
    ) > "$R/gpu$g.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  smi_stop
  grep -h "^\[reproduce\]" "$R"/gpu*.log
  echo "[anyflow] repro: $((SECONDS - t0)) s, status $status"
fi

# The CLIP score runs on GPU 0 next to the site clips, so no GPU waits for it.
clip_pid=
if has clip; then
  CUDA_VISIBLE_DEVICES=0 py "$HERE/clip_score.py" --clip-dir "$MODELS/CLIP-ViT-H-14-laion2B-s32B-b79K" --run-dir "$R" \
    > "$R/clip.log" 2>&1 &
  clip_pid=$!
fi

if has site; then
  t0=$SECONDS
  mkdir -p "$SITE" || exit 1
  seed_opt=()
  [[ -n $SITE_SEEDS ]] && read -r -a seed_opt <<< "--seeds $SITE_SEEDS"
  smi_start "$SITE"
  pids=()
  for ((g = 0; g < NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=$g py "$HERE/site_clips.py" generate --models "$MODELS" --out "$SITE" --shard "$g" \
      --num-shards "$NGPU" --num-frames "$NUM_FRAMES" --batch-size "$SITE_BATCH" "${seed_opt[@]}" > "$SITE/gpu$g.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  smi_stop
  py "$HERE/site_clips.py" merge --out "$SITE" "${seed_opt[@]}" || status=1
  echo "[anyflow] site: $((SECONDS - t0)) s, status $status"
fi

if has pilot; then
  t0=$SECONDS
  read -r -a PILOT_LIST <<< "$PILOT_BATCHES"
  read -r -a PILOT_SEED_LIST <<< "$PILOT_SEEDS"
  mkdir -p "$R/pilot_logs" || exit 1
  smi_start "$R/pilot_logs"
  pids=()
  for ((g = 0; g < NGPU && g < ${#PILOT_LIST[@]}; g++)); do
    b=${PILOT_LIST[g]}
    mkdir -p "$R/pilot_b$b" || exit 1
    CUDA_VISIBLE_DEVICES=$g py "$HERE/site_clips.py" generate --models "$MODELS" --out "$R/pilot_b$b" --shard 0 \
      --num-shards 1 --num-frames "$NUM_FRAMES" --batch-size "$b" --limit "$PILOT_CLIPS" --seeds "${PILOT_SEED_LIST[@]}" \
      > "$R/pilot_b$b/gpu$g.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  smi_stop
  grep -h "^\[site_clips\]" "$R"/pilot_b*/gpu*.log
  echo "[anyflow] pilot: $((SECONDS - t0)) s, status $status"
fi

if [[ -n $clip_pid ]]; then
  wait "$clip_pid" || status=1
  grep -h "^\[clip_score\]" "$R/clip.log"
fi

if has summary; then
  py "$HERE/summarize.py" --run-dir "$R" --name "$RUN" --job "$JOB" --site-dir "$SITE" --gpus "$NGPU" || status=1
fi
echo "[anyflow] done, status $status"
exit $status
