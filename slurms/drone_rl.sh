#!/bin/bash
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
#SBATCH --job-name=drone_rl
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Drone RL lesson (integrations/drone_mujoco/rl): PPO on the Skydio X2 gate course, CPU only, one whole node.
# Submit from the repository root (a CPU node with 128 or more cores is best):
#
#   tools/submit.sh slurms/drone_rl.sh
#   tools/submit.sh --export=ALL,STEPS_A=20000000,STEPS_B=20000000 slurms/drone_rl.sh
#
# Phases, all on the cores of this node:
#   1. unit tests of scene/ and rl/
#   2. nine PPO runs at the same time, seeds 0 1 2:
#        A        stage A (nominal) for STEPS_A + STEPS_B steps; checkpoint at STEPS_A
#        AB       stage B (randomized) for STEPS_B steps, from the stage-A checkpoint at STEPS_A
#        scratch  stage B conditions for STEPS_A + STEPS_B steps from random weights
#      Each run gets WORKERS simulation processes (16 vehicles each) and one learner (2 threads).
#   3. the offline dataset from the seed-0 stage-A checkpoint (starts as soon as it exists)
#   4. held-out evaluation (evaluate.py PROTOCOL, 256 episodes) of the PID and of every final policy
#      and of the stage-A checkpoints at STEPS_A; nominal-track evaluation of each
# Variables: STEPS_A, STEPS_B (default 50000000 each), WORKERS (default: cores / 6 - 1),
#            DATASET (1: build the offline dataset, default 1), RUN (default $IMV_DATA/drone_mujoco/runs/JOB).
# Python: the uv environment $IMV_DATA/drone_mujoco/venv (pins: integrations/drone_mujoco/rl/requirements.lock.txt).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual}
PY=${PY:-$IMV_DATA/drone_mujoco/venv/bin/python}
STEPS_A=${STEPS_A:-50000000}
STEPS_B=${STEPS_B:-50000000}
DATASET=${DATASET:-1}
RUN=${RUN:-$IMV_DATA/drone_mujoco/runs/$JOB}
NCPU=$(nproc)
WORKERS=${WORKERS:-$((NCPU / 6 - 1))}  # 6 runs fill the node; the 3 B runs later oversubscribe it 1.5 times
((WORKERS < 2)) && WORKERS=2
export PYTHONNOUSERSITE=1 PYTHONPATH=$REPO
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONHOME
[[ -x $PY ]] || { echo "[drone_rl] $PY is missing (see the README, Prerequisites)" >&2; exit 2; }
mkdir -p "$RUN"
ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk 'END {print $NF}') || true
echo "[drone_rl] job $JOB on ${ALIAS:-node-unknown}: $NCPU cores, $WORKERS workers per run, STEPS_A=$STEPS_A STEPS_B=$STEPS_B"
echo "{\"job\": \"$JOB\", \"node\": \"${ALIAS:-node-unknown}\", \"cores\": $NCPU, \"workers_per_run\": $WORKERS, \"steps_a\": $STEPS_A, \"steps_b\": $STEPS_B, \"cpu\": \"$(lscpu | sed -n 's/^Model name: *//p')\"}" > "$RUN/job.json"
# CPU load and memory every 30 s (no GPU in this job)
(while true; do echo "$(date +%s) $(cut -d' ' -f1-3 /proc/loadavg) $(free -m | awk '/Mem:/ {print $3}')"; sleep 30; done) > "$RUN/load.txt" &
LOADMON=$!

echo "[drone_rl] phase 1: unit tests"
$PY -m pytest -q -p no:cacheprovider integrations/drone_mujoco/scene integrations/drone_mujoco/rl > "$RUN/pytest.txt" 2>&1
echo "[drone_rl] pytest exit $? ($(tail -1 "$RUN/pytest.txt"))"

echo "[drone_rl] phase 2: training"
T0=$(date +%s)
CKPT_A=$(printf 'ckpt_%04dM.pt' $((STEPS_A / 1000000)))
pids=()
for s in 0 1 2; do
  $PY -m integrations.drone_mujoco.rl.train --stage A --steps $((STEPS_A + STEPS_B)) --seed $s --workers "$WORKERS" \
    --save-every "$STEPS_A" --run-dir "$RUN/A_s$s" > "$RUN/A_s$s.log" 2>&1 &
  pids+=($!)
  $PY -m integrations.drone_mujoco.rl.train --stage scratch --steps $((STEPS_A + STEPS_B)) --seed $s --workers "$WORKERS" \
    --save-every "$STEPS_A" --run-dir "$RUN/scratch_s$s" > "$RUN/scratch_s$s.log" 2>&1 &
  pids+=($!)
  $PY -m integrations.drone_mujoco.rl.train --stage B --steps "$STEPS_B" --seed $s --workers "$WORKERS" \
    --init "$RUN/A_s$s/$CKPT_A" --wait-for-init 43200 --save-every "$STEPS_B" --run-dir "$RUN/AB_s$s" > "$RUN/AB_s$s.log" 2>&1 &
  pids+=($!)
done
if [[ $DATASET == 1 ]]; then
  (
    while [[ ! -f $RUN/A_s0/$CKPT_A ]]; do sleep 30; done
    $PY -m integrations.drone_mujoco.rl.dataset --ppo "$RUN/A_s0/$CKPT_A" --procs 16 \
      --out "$IMV_DATA/drone_mujoco/offline/x2_gates_mixed.hdf5" > "$RUN/dataset.log" 2>&1
    echo "[drone_rl] dataset exit $?"
  ) &
  DSPID=$!
fi
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
echo "[drone_rl] training done in $(($(date +%s) - T0)) s, failed runs: $fail"
[[ $DATASET == 1 ]] && wait "$DSPID"

echo "[drone_rl] phase 3: evaluation"
T1=$(date +%s)
mkdir -p "$RUN/eval"
policies=("pid")
for s in 0 1 2; do
  policies+=("$RUN/A_s$s/$CKPT_A" "$RUN/A_s$s/final.pt" "$RUN/AB_s$s/final.pt" "$RUN/scratch_s$s/final.pt")
done
name_of() { if [[ $1 == pid ]]; then echo pid; else echo "$(basename "$(dirname "$1")")_$(basename "$1" .pt)"; fi; }
PAR=$((NCPU / 16))
((PAR < 1)) && PAR=1
epids=()
for p in "${policies[@]}"; do
  n=$(name_of "$p")
  ( $PY -m integrations.drone_mujoco.rl.evaluate --policy "$p" --procs 16 --out "$RUN/eval/heldout_$n.json" >> "$RUN/eval/eval.log" 2>&1
    $PY -m integrations.drone_mujoco.rl.evaluate --policy "$p" --protocol nominal --procs 1 --out "$RUN/eval/nominal_$n.json" >> "$RUN/eval/eval.log" 2>&1 ) &
  epids+=($!)
  while (($(jobs -rp | wc -l) > PAR + 1)); do sleep 5; done  # +1: the load monitor
done
for p in "${epids[@]}"; do wait "$p"; done
echo "[drone_rl] evaluation done in $(($(date +%s) - T1)) s"
kill "$LOADMON" 2>/dev/null
cat "$RUN/eval/eval.log"
echo "[drone_rl] done: $RUN"
