#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
# imv-gpu: default  # bfloat16 needs an Ampere or newer GPU (the V100 fails); uses all GPUs of the node
#SBATCH --job-name=anysplat
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The AnySplat lesson (integrations/anysplat/README.md), all GPU stages. Submit from the repository root:
#
#   tools/submit.sh slurms/anysplat.sh
#   tools/submit.sh --export=ALL,STAGES="experiment" slurms/anysplat.sh
#   tools/submit.sh --time=0-04:00:00 --export=ALL,STAGES="scenes tests bench experiment fit proof",VIEWS=80,\
#     SEEDS_SCN=16,N_EXP="2 4 8 16 32 64",P_EXP=3,FIT_BATCH=bench,PROOF_SEEDS=10,P_PROOF=5,\
#     SCENES_DIR=$IMV_DATA/anysplat/scenes80 slurms/anysplat.sh      (the results of the README, job 26188120)
#
# Install once, on a machine with internet (the job runs with HF_HUB_OFFLINE=1):
#   bash integrations/anysplat/install_env.sh
#   $IMV_DATA/anysplat/venv/bin/python -m integrations.anysplat.fetch_eyeful --out $IMV_DATA/anysplat/eyeful
#
# Stages:
#   scenes      MuJoCo scenes with exact K, poses and depth (pixi env pora, called directly; CPU pool, EGL)
#   tests       pytest of integrations/anysplat/tests on GPU 0 (the GPU tests need bfloat16)
#   bank        AnySplat background banks from the Eyeful Tower subset (GPU 0)
#   bench       views per second of the per-scene fit against batch size and processes per GPU (GPU 0);
#               writes $R/bench/bench.json, which FIT_BATCH=bench reads
#   experiment  AnySplat on the scenes, N from N_EXP (P_EXP processes per GPU)
#   vrnerf      the VR-NeRF rows of the paper's Table 1 on the Eyeful Tower subset (one shard per GPU)
#   fit         seconds per scene: AnySplat, AnySplat + post-optimisation, per-scene gsplat
#   proof       gate-corner training with AnySplat backgrounds against procedural ones (pora env; needs bank)
# scenes, tests and bank run first; then the GPU stages run one after the other on each GPU, all 4 GPUs at
# the same time; the proof data (CPU) is made in parallel. The job writes $R/gpu_util.csv (nvidia-smi every 30 s).
#
# Settings: STAGES (default "scenes tests bank experiment vrnerf fit proof"), RUN (default the job id),
# SMOKE=1 (1 seed, N = 2 and 8, short fits, small proof), VIEWS (cameras per scene, 40), SEEDS_SCN (8),
# N_EXP ("2 4 8 16 32"), P_EXP (experiment processes per GPU, 1), FIT_BATCH (views per fit step, 1, or
# "bench"), FIT_PROCS (fit processes per GPU, 1; FIT_BATCH=bench sets it), PROOF_SEEDS (3), P_PROOF (1).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
ROOT=${ANYSPLAT_ROOT:-$IMV_DATA/anysplat}
STAGES=${STAGES:-scenes tests bank experiment vrnerf fit proof}
RUN=${RUN:-${SLURM_JOB_ID:-local}}
SMOKE=${SMOKE:-0}
R=$ROOT/runs/$RUN
SCN=${SCENES_DIR:-$ROOT/scenes}
PY=$ROOT/venv/bin/python
mkdir -p "$R" "$SCN" || exit 1
export HF_HOME=$ROOT/hf_home TORCH_HOME=$ROOT/torch_home HF_HUB_OFFLINE=1 MUJOCO_GL=egl
PORA=$REPO/.pixi/envs/pora/bin/python
BANKS=${BANKS:-$ROOT/banks}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
NGPU=$(nvidia-smi -L | wc -l)
echo "[anysplat] run $R, stages: $STAGES, GPUs: $NGPU, cores: $(OMP_NUM_THREADS= nproc)"  # nproc obeys OMP_NUM_THREADS
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$R/gpu_util.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

py() { env -u PYTHONPATH PYTHONNOUSERSITE=1 "$PY" "$@"; }
has() { [[ " $STAGES " == *" $1 "* ]]; }

VIEWS=${VIEWS:-40}
SEEDS_SCN=${SEEDS_SCN:-8}
N_EXP=${N_EXP:-2 4 8 16 32}
P_EXP=${P_EXP:-1}
FIT_BATCH=${FIT_BATCH:-1}
FIT_PROCS=${FIT_PROCS:-1}
PROOF_SEEDS=${PROOF_SEEDS:-3}
P_PROOF=${P_PROOF:-1}
echo "[anysplat] views $VIEWS, seeds $SEEDS_SCN, N $N_EXP, P_EXP $P_EXP, FIT_BATCH $FIT_BATCH, PROOF_SEEDS $PROOF_SEEDS, P_PROOF $P_PROOF"

if has scenes; then
  t0=$SECONDS
  if [[ $SMOKE == 1 ]]; then seeds="0"; else seeds=$(seq -s ' ' 0 $((SEEDS_SCN - 1))); fi
  # shellcheck disable=SC2086
  env -u PYTHONPATH PYTHONNOUSERSITE=1 "$PORA" -m integrations.anysplat.scenes --views "$VIEWS" \
    --out "$SCN" --seeds $seeds --coarse --plain --pp-shift --workers 64 > "$R/scenes.log" 2>&1 || { echo "scenes failed"; exit 1; }
  echo "[anysplat] scenes: $(ls "$SCN"/*.npz | wc -l) files, $((SECONDS - t0)) s"
fi

if has tests; then
  CUDA_VISIBLE_DEVICES=0 ANYSPLAT_TEST_SCENE=$(ls "$SCN"/orbit_tex_s0.npz 2>/dev/null) \
    py -m pytest -q integrations/anysplat/tests --junitxml="$R/tests.xml" > "$R/tests.log" 2>&1
  echo "[anysplat] tests exit $?: $(tail -n 1 "$R/tests.log")"
fi

if has bank; then
  t0=$SECONDS
  mkdir -p "$BANKS"
  if [[ $SMOKE == 1 ]]; then nb=(200 50); else nb=(3000 1000); fi
  CUDA_VISIBLE_DEVICES=0 py -m integrations.anysplat.background --eyeful "$ROOT/eyeful" \
    --scenes apartment kitchen raf_furnishedroom --out "$BANKS/bank_train.npz" --n "${nb[0]}" > "$R/bank.log" 2>&1 &&
    CUDA_VISIBLE_DEVICES=0 py -m integrations.anysplat.background --eyeful "$ROOT/eyeful" \
      --scenes workshop --out "$BANKS/bank_heldout.npz" --n "${nb[1]}" --seed 1 >> "$R/bank.log" 2>&1
  echo "[anysplat] bank exit $? after $((SECONDS - t0)) s"
fi

# shellcheck disable=SC2206
EXTRA_EXP=(--n-views $N_EXP); EXTRA_FIT=(); EXTRA_VR=(); PROOF_SIZE=(); PROOF_STEPS=(); BENCH_VIEWS=2000
if [[ $SMOKE == 1 ]]; then
  EXTRA_EXP=(--n-views 2 8 --limit 1); EXTRA_FIT=(--n-views 8 --steps-depth 500 --steps-any 250)
  PROOF_SIZE=(--small); PROOF_STEPS=(--steps 200); BENCH_VIEWS=200
fi
PROOF_DATA=${PROOF_DATA:-$ROOT/proof_data}
# The proof data (CPU, MuJoCo) is made while the GPUs run the first stages; the proof training waits for it.
DATA_DONE="$R/proof_data.done"
rm -f "$DATA_DONE"
if has proof; then
  (
    t0=$SECONDS
    env -u PYTHONPATH PYTHONNOUSERSITE=1 "$PORA" -m integrations.anysplat.background_proof data --banks "$BANKS" \
      --data "$PROOF_DATA" --workers 64 "${PROOF_SIZE[@]}" > "$R/proof_data.log" 2>&1
    rc=$?
    echo "[anysplat] proof data exit $rc after $((SECONDS - t0)) s"
    echo "$rc" > "$DATA_DONE"
  ) &
  data_pid=$!
fi

# The bench runs on GPU 0 before its other stages: batch sweep with one process, then processes at the
# chosen batch (copies start together at a file barrier).
bench() {
  local b=$R/bench scene t0=$SECONDS
  scene=$(ls "$SCN"/orbit_coarse_s0.npz)
  mkdir -p "$b"
  rm -f "$b/bench.done"
  for bs in 1 2 4 8; do
    py -m integrations.anysplat.fit_bench run --scene "$scene" --n 32 --batch "$bs" --views "$BENCH_VIEWS" --out "$b" >> "$b/bench.log" 2>&1
  done
  py -m integrations.anysplat.fit_bench choose --dir "$b" >> "$b/bench.log" 2>&1
  local B
  B=$(py -c "import json; print(json.load(open('$b/bench.json'))['batch'])")
  for P in 2 4 8; do
    local ps=()
    for ((r = 0; r < P; r++)); do
      py -m integrations.anysplat.fit_bench run --scene "$scene" --n 32 --batch "$B" --views "$BENCH_VIEWS" --out "$b" \
        --nprocs "$P" --rank "$r" --barrier "$b/barrier_p$P" >> "$b/bench.log" 2>&1 &
      ps+=($!)
    done
    wait "${ps[@]}"
  done
  py -m integrations.anysplat.fit_bench choose --dir "$b" >> "$b/bench.log" 2>&1
  echo "[anysplat] bench exit $? after $((SECONDS - t0)) s: $(tr -d '\n ' < "$b/bench.json" | cut -c1-120)"
  touch "$b/bench.done"
}

# run_procs NAME P GPU CMD...: P copies of CMD on this GPU; the word @SHARD@ in CMD becomes gpu * P + k.
# The caller gives --num-shards NGPU * P. Waits for all copies.
run_procs() {
  local name=$1 P=$2 i=$3; shift 3
  local ps=() t0=$SECONDS k rc=0
  for ((k = 0; k < P; k++)); do
    local sh=$((i * P + k)) ns=$((NGPU * P))
    "${@//@SHARD@/$sh}" > "$R/${name}_${sh}.log" 2>&1 &
    ps+=($!)
  done
  for p in "${ps[@]}"; do wait "$p" || rc=$?; done
  echo "[anysplat] gpu $i $name ($P processes) exit $rc after $((SECONDS - t0)) s"
}

gpu_chain() {
  local i=$1
  export CUDA_VISIBLE_DEVICES=$i
  if [[ $i == 0 ]] && has bench; then bench; fi
  if has experiment; then
    run_procs experiment "$P_EXP" "$i" env -u PYTHONPATH PYTHONNOUSERSITE=1 "$PY" -m integrations.anysplat.experiment \
      --scenes "$SCN" --out "$R/experiment" --shard @SHARD@ --num-shards $((NGPU * P_EXP)) "${EXTRA_EXP[@]}"
  fi
  if has vrnerf; then
    run_procs vrnerf 1 "$i" env -u PYTHONPATH PYTHONNOUSERSITE=1 "$PY" -m integrations.anysplat.reproduce_vrnerf \
      --data "$ROOT/eyeful" --out "$R/vrnerf" --shard @SHARD@ --num-shards "$NGPU" "${EXTRA_VR[@]}"
  fi
  if has fit; then
    local fb=$FIT_BATCH fp=$FIT_PROCS
    if [[ $fb == bench ]]; then
      while [[ ! -f $R/bench/bench.done ]]; do sleep 10; done
      fb=$(py -c "import json; print(json.load(open('$R/bench/bench.json'))['batch'])")
      fp=$(py -c "import json; print(json.load(open('$R/bench/bench.json'))['procs_per_gpu'])")
    fi
    run_procs fit "$fp" "$i" env -u PYTHONPATH PYTHONNOUSERSITE=1 "$PY" -m integrations.anysplat.compare_fit \
      --scenes "$SCN" --out "$R/fit" --shard @SHARD@ --num-shards $((NGPU * fp)) --batch-views "$fb" \
      --procs-per-gpu "$fp" "${EXTRA_FIT[@]}"
  fi
  if has proof; then
    while [[ ! -f $DATA_DONE ]]; do sleep 10; done
    run_procs proof "$P_PROOF" "$i" env -u PYTHONPATH PYTHONNOUSERSITE=1 "$PORA" -m integrations.anysplat.background_proof \
      train --banks "$BANKS" --data "$PROOF_DATA" --out "$R/proof" --shard @SHARD@ --nshards $((NGPU * P_PROOF)) \
      --seeds "$PROOF_SEEDS" "${PROOF_SIZE[@]}" "${PROOF_STEPS[@]}"
  fi
}

t0=$SECONDS
pids=()
for ((i = 0; i < NGPU; i++)); do
  gpu_chain "$i" &
  pids+=($!)
done
wait "${pids[@]}" ${data_pid:+"$data_pid"}  # not a bare "wait": it would also wait for the nvidia-smi logger
echo "[anysplat] GPU stages done after $((SECONDS - t0)) s"
if has proof; then
  env -u PYTHONPATH PYTHONNOUSERSITE=1 "$PORA" -m integrations.anysplat.background_proof summary --out "$R/proof" \
    > "$R/proof_summary.log" 2>&1
fi
awk -F', ' 'NR > 1 {gsub(/ %/, "", $3); s[$2] += $3; n[$2]++} END {for (g in s) printf "[anysplat] gpu %s mean util %.1f %%\n", g, s[g] / n[g]}' "$R/gpu_util.csv"
