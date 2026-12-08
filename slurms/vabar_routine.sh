#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
# imv-gpu: default  # one GPU; the scripted routines need no renderer
#SBATCH --job-name=vabar_routine
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Run VABAR (third_party/VABAR, unchanged) on frozen benchmark cells with its scripted routines.
# Lesson and results: integrations/vabar/README.md. Submit from the repository root:
#
#   tools/submit.sh slurms/vabar_routine.sh
#   tools/submit.sh --export=ALL,CELLS="tool_hanging/L1" slurms/vabar_routine.sh      # one cell
#   tools/submit.sh --export=ALL,CELLS="",RECORD=0 slurms/vabar_routine.sh            # only the seed check
#
# Phases:
#   A  seed check of each of the 12 cells: upstream draws each frozen instance again and compares the poses.
#   B  the scripted routine of upstream on each cell of CELLS, 30 frozen instances for each cell.
#      Not each cell ships a routine: the level-2 documents of tool hanging have none.
#   C  one recorded episode with the tiled renderer (a video for the lesson).
#   D  the collector of the lesson reads the upstream records and writes the results file.
#
# A routine reads the state of the simulator. It is the solution that a person wrote by hand, not an agent.
# The benchmark scores graphs. A graph needs a VLM key and a gated perception model; this job needs neither.
#
# Variables:
#   CELLS    cells of phase B. Default "tool_hanging/L1". Empty skips the phase.
#   LIMIT    instances for each cell. Default 30.
#   WORKERS  processes of phase B. Default 3 (a GPU with 40 GB; upstream plans 7 GB for each process).
#   RECORD   0 skips phase C. Default 1.
#   NAME     name of the results file, without the ending. Default upstream_routine.
#   VB       data folder. Default $IMV_DATA/vabar
#   PY       Python of the upstream uv environment. Default third_party/VABAR/.venv/bin/python
#   RUN      output folder. Default $VB/runs/<job id>
# Outputs: $RUN/verify/*.txt, $RUN/routine/<cell>/ (the upstream run folders), $RUN/logs/*.log,
#          and integrations/vabar/results/upstream_routine.json.
#
# Install the upstream environment once, on a login node (it needs the network, about 12 GB):
#   cd third_party/VABAR && UV_NO_GROUP=rtx pixi exec uv sync --managed-python --python 3.12
# UV_NO_GROUP=rtx leaves the RTX renderer out. Its wheel needs glibc 2.35 or newer.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"

CELLS=${CELLS-tool_hanging/L1}
LIMIT=${LIMIT:-30}
WORKERS=${WORKERS:-3}
RECORD=${RECORD:-1}
NAME=${NAME:-upstream_routine}
VB=${VB:-$IMV_DATA/vabar}
UP=$REPO/third_party/VABAR
PY=${PY:-$UP/.venv/bin/python}
JOB=${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}
RUN=${RUN:-$VB/runs/$JOB}

[[ -x $PY ]] || { echo "[vabar_routine] $PY is missing. Run the install block in this file." >&2; exit 2; }
[[ -f $UP/benchmark/vabar_v1.json ]] || { echo "[vabar_routine] $UP is empty. Run: git submodule update --init third_party/VABAR" >&2; exit 2; }
mkdir -p "$RUN/logs" "$RUN/verify" "$RUN/routine" "$VB/warp_cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export WARP_CACHE_PATH=$VB/warp_cache MPLCONFIGDIR=$RUN/mpl

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1)
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1)
COMMIT=$(git -C "$UP" rev-parse --short HEAD)
# The results file holds a pseudonym of the node, never its name.
HOST_LABEL=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname)" 2>/dev/null | awk 'END {print $NF}')
echo "[vabar_routine] job $JOB, GPU ${GPU_NAME:-none}, ${GPU_MEM:-0} MiB, driver ${DRIVER:-none}, upstream $COMMIT"
echo "[vabar_routine] output $RUN"
T_START=$(date +%s)

# ---------------------------------------------------------------- phase A: the seed check of each cell
ALL_CELLS=$(cd "$UP" && "$PY" -m vabar bench --list 2>/dev/null | awk '{print $1}')
for cell in $ALL_CELLS; do
  name=${cell//\//_}
  (cd "$UP" && CUDA_VISIBLE_DEVICES="" "$PY" -m vabar bench --cell "$cell" --verify) > "$RUN/verify/$name.txt" 2> "$RUN/logs/verify_$name.log"
  echo "[vabar_routine] verify $cell: exit $?, $(grep -c '^ok ' "$RUN/verify/$name.txt") ok, $(grep -c '^BAD' "$RUN/verify/$name.txt") bad"
done

# ---------------------------------------------------------------- phase B: the scripted routine on frozen cells
[[ -n $GPU_NAME ]] || { echo "[vabar_routine] no GPU on this node: phases B and C skipped" >&2; CELLS="" RECORD=0; }
for cell in $CELLS; do
  name=${cell//\//_}
  suite=$(cd "$UP" && "$PY" -m vabar bench --list 2>/dev/null | awk -v c="$cell" '$1 == c {print $3}')
  t0=$(date +%s)
  # One world for each process: a routine drives one world at a time, so the batched "fleet" run refuses it.
  # WORKERS processes share the GPU as plain processes (mps=false): this job starts no MPS daemon.
  (cd "$UP" && "$PY" -m vabar bench --cell "$cell" --solve routine --limit "$LIMIT" \
     --set "suites.$suite.num_worlds=1" --set "suites.$suite.workers=$WORKERS" --set mps=false \
     --out "$RUN/routine/$name") > "$RUN/logs/routine_$name.log" 2>&1
  code=$?
  echo "$code $(($(date +%s) - t0))" > "$RUN/routine/$name.exit"
  echo "[vabar_routine] routine $cell: exit $code, $(($(date +%s) - t0)) s, $(find "$RUN/routine/$name" -name episode_results.jsonl -exec cat {} + 2>/dev/null | wc -l) episode records"
done

# ---------------------------------------------------------------- phase C: one recorded episode
if [[ $RECORD == 1 ]]; then
  t0=$(date +%s)
  (cd "$UP" && "$PY" -m vabar run --task tool_hanging/wrenches_level1 --solve routine --episodes 1 \
     --record --renderer tiled --out "$RUN/record") > "$RUN/logs/record.log" 2>&1
  echo "[vabar_routine] record: exit $?, $(($(date +%s) - t0)) s, $(find "$RUN/record" -name '*.mp4' 2>/dev/null | wc -l) video file(s)"
fi

# ---------------------------------------------------------------- phase D: the results file of the lesson
pixi run --frozen -e pora python -m integrations.vabar.upstream_runs collect "$RUN" \
  --job "$JOB" --host "${HOST_LABEL:-unknown}" --gpu "${GPU_NAME:-none}" --gpu-mib "${GPU_MEM:-0}" \
  --driver "${DRIVER:-none}" --commit "$COMMIT" --name "$NAME"
echo "[vabar_routine] collector: exit $?, total $(($(date +%s) - T_START)) s"
