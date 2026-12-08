#!/bin/bash
#SBATCH --time=0-00:40:00
#SBATCH --nodes=1
# imv-gpu: default  # small VLA servers (RADIO-B and a DDPM head); any Ampere GPU or newer
#SBATCH --job-name=rerun_web_vla
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# SO-101 episodes of the Nemotron-VLA checkpoints as Rerun recordings (integrations/rerun_web/README.md).
# Submit from the repository root:
#
#   tools/submit.sh integrations/rerun_web/vla_episodes.sh
#
# The job uses the whole node: one VLA server for each GPU (vla/nemotron_vla/serve.py), each with its own MuJoCo
# client (rollout.py vla) on the CPU, all in parallel. Then write_rrd.py turns the episodes into .rrd files.
# It needs the environments and checkpoints of the Nemotron-VLA lesson (slurms/nemotron_vla.sh) and the
# Rerun environment of this lesson (install_env.sh).
#
# Settings:
#   RUN   run folder of the Nemotron-VLA lesson under $IMV_DATA/nemotron_vla/runs. Default "main"
#   OUT   output folder. Default $IMV_DATA/rerun_web/episodes/vla_<job id>

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
NVLA=${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}
export NEMOTRON_VLA_ROOT=$NVLA
RUN=${RUN:-main}
CKPT=$NVLA/runs/$RUN/ckpt
PY=$NVLA/venv/bin/python
PGPY=$NVLA/playground_src/.venv/bin/python
RRPY=$IMV_DATA/rerun_web/venv/bin/python
OUT=${OUT:-$IMV_DATA/rerun_web/episodes/vla_${SLURM_JOB_ID:-manual}}
mkdir -p "$OUT" || exit 1

export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MKL_CBWR=COMPATIBLE ATEN_CPU_CAPABILITY=default
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
export PYTHONPATH=$REPO

step() { echo "[rerun_web_vla] $(date +%H:%M:%S) $*"; }
fail() { echo "[rerun_web_vla] FAILED: $*" >&2; exit 1; }
for f in "$PY" "$PGPY" "$RRPY"; do [[ -x $f ]] || fail "missing environment: $f"; done

# One line for each server: checkpoint, instruction set, label, episodes (GOAL:SEED). The seeds are those of the
# lesson's evaluation (vla/nemotron_vla, SO101_EVAL_SEED = 10000), so each episode has a reference result.
TASKS=(
  "so101_state_centered|train|VLA, state + centered text (training instructions)|left:10000 right:10001"
  "so101_state|train|VLA, state (picks the side at chance)|left:10000 right:10001 right:10003"
  "so101_state_centered|paraphrase|VLA, state + centered text (new wording)|left:10000 right:10001"
  "so101_vision|train|VLA, vision (cube from the cameras)|left:10000 right:10011"
)
NGPU=$(nvidia-smi -L | wc -l)
step "job ${SLURM_JOB_ID:-manual} node $(hostname) GPUs $NGPU cores ${SLURM_CPUS_ON_NODE:-$(nproc --all)} out $OUT"
nvidia-smi --query-gpu=index,name --format=csv,noheader | tee "$OUT/gpus.txt"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > "$OUT/gpu_util.csv" &
SAMPLER=$!

START=$(date +%s)
PIDS=()
for i in "${!TASKS[@]}"; do
  IFS='|' read -r ckpt set label episodes <<< "${TASKS[$i]}"
  gpu=$(( i % NGPU ))
  gpu_name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
  port_file=$OUT/server_$i.port
  rm -f "$port_file"
  step "server $i on GPU $gpu: $ckpt ($set) episodes $episodes"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -m vla.nemotron_vla.serve --checkpoint "$CKPT/$ckpt.pt" --port-file "$port_file" \
      > "$OUT/serve_$i.log" 2>&1 &
  PIDS+=($!)
  # shellcheck disable=SC2086  # the episodes are separate words
  CUDA_VISIBLE_DEVICES=$gpu MUJOCO_EGL_DEVICE_ID=0 "$PGPY" -m integrations.rerun_web.rollout vla --port-file "$port_file" --set "$set" \
      --label "$label" --gpu-name "$gpu_name" --episodes $episodes --out "$OUT" --wait 900 \
      > "$OUT/rollout_$i.log" 2>&1 &
  PIDS+=($!)
done
STATUS=0
for p in "${PIDS[@]}"; do wait "$p" || STATUS=1; done
kill "$SAMPLER" 2>/dev/null
step "episodes done in $(( $(date +%s) - START )) s, status $STATUS"
grep -h "^\[rollout\] so101" "$OUT"/rollout_*.log
grep -h "actions," "$OUT"/serve_*.log
[[ $STATUS == 0 ]] || { tail -n 20 "$OUT"/rollout_*.log "$OUT"/serve_*.log >&2; fail "episodes"; }

step "write .rrd files"
"$RRPY" -m integrations.rerun_web.write_rrd "$OUT"/so101_*.npz --out "$OUT/rrd" || fail "write_rrd"
"$RRPY" - "$OUT/gpu_util.csv" <<'PY'
import csv, sys
from collections import defaultdict
util = defaultdict(list)
for row in csv.reader(open(sys.argv[1])):
    if len(row) >= 3 and row[1].strip().isdigit():
        util[int(row[1])].append(float(row[2].strip().split()[0]))
for gpu, values in sorted(util.items()):
    print(f"[rerun_web_vla] GPU {gpu}: mean utilization {sum(values) / len(values):.1f} % over {len(values)} samples")
PY
step "done"
