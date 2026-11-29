#!/bin/bash
#SBATCH --time=0-00:30:00
#SBATCH --nodes=1
#SBATCH --partition=maxcpu
#SBATCH --job-name=object_map_rerun
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Object map lab with Rerun, headless: tests, then the scenario over several seeds, then the evaluation
# from the recordings (dataframe API). CPU only: depth and segmentation come from ray casting.
# Lesson: perception/object_map/README.md. Submit from the repository root:
#
#   sbatch slurms/object_map_rerun.sh
#   sbatch --export=ALL,SEEDS="0 1",FRAMES=60,SWEEP="" slurms/object_map_rerun.sh    # smoke test
#   sbatch --partition=allcpu slurms/object_map_rerun.sh                             # when maxcpu is full
#
# Variables:
#   SEEDS     seeds of the detector errors. Default "0 1 2 3 4".
#   FRAMES    frames of one run. Default 120 (12 s at 10 Hz).
#   SWEEP     values of M for the study of the M-of-N rule (N = M + 2). Default "1 3 5". Empty: no study.
#   VENV      the uv venv with rerun-sdk 0.44.0. Default /data/dust/group/it/crystalsfirst/aytac/rerun_env/venv.
#   OUT_ROOT  parent of the recording directories.
#             Default /data/dust/group/it/crystalsfirst/aytac/rerun_env/recordings.
# Outputs:
#   $OUT_ROOT/JOBID/object_map_seedN.rrd          one recording for each seed
#   $OUT_ROOT/JOBID/compare_seed0.rrd             seed 0 with M = 3 and with M = 1, side by side
#   $OUT_ROOT/JOBID/sweep/mM/object_map_seedN_mM.rrd
#   perception/object_map/figures/{object_map_eval.json, 0*.png}
#
# Install (one time, on a login node; the repository environments stay as they are):
#   source /etc/profile.d/modules.sh && module load maxwell pixi
#   pixi exec uv venv --python 3.12 /data/dust/group/it/crystalsfirst/aytac/rerun_env/venv
#   pixi exec uv pip install --python /data/dust/group/it/crystalsfirst/aytac/rerun_env/venv/bin/python \
#       "rerun-sdk[catalog]==0.44.0" numpy scipy mujoco scikit-image matplotlib pytest polars

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
SEEDS=${SEEDS-0 1 2 3 4}
FRAMES=${FRAMES:-120}
SWEEP=${SWEEP-1 3 5}
VENV=${VENV:-/data/dust/group/it/crystalsfirst/aytac/rerun_env/venv}
OUT_ROOT=${OUT_ROOT:-/data/dust/group/it/crystalsfirst/aytac/rerun_env/recordings}
OUT=$OUT_ROOT/${SLURM_JOB_ID:-local}
PY=$VENV/bin/python
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_object_map
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

[[ -x $PY ]] || { echo "[object_map] $PY is missing. See the install note in this file." >&2; exit 2; }
cd "$REPO"
[[ -d perception/object_map ]] || { echo "[object_map] $REPO is not the repository root." >&2; exit 2; }
mkdir -p "$OUT"
echo "[object_map] host $(hostname), job ${SLURM_JOB_ID:-local}, out $OUT"
"$PY" -c "import rerun, mujoco, numpy; print('[object_map] rerun-sdk', rerun.__version__, 'mujoco', mujoco.__version__, 'numpy', numpy.__version__)"

echo "[object_map] step 1: tests"
"$PY" -m pytest -q -p no:cacheprovider -W ignore::DeprecationWarning perception/object_map

echo "[object_map] step 2: one recording for each seed"
for SEED in $SEEDS; do
    "$PY" -m perception.object_map.run --seed "$SEED" --frames "$FRAMES" --out "$OUT"
done

echo "[object_map] step 3: the M-of-N study"
for M in $SWEEP; do
    for SEED in $SEEDS; do
        "$PY" -m perception.object_map.run --seed "$SEED" --frames "$FRAMES" --confirm-hits "$M" \
            --confirm-window $(( M + 2 )) --name "seed${SEED}_m${M}" --out "$OUT/sweep/m$M"
    done
done

echo "[object_map] step 4: the evaluation from the recordings"
ARGS=("$OUT" --json perception/object_map/figures/object_map_eval.json --figures perception/object_map/figures)
[[ -n $SWEEP ]] && ARGS+=(--sweep "$OUT/sweep")
"$PY" -m perception.object_map.query "${ARGS[@]}"

FIRST=${SEEDS%% *}
if [[ -f $OUT/sweep/m1/object_map_seed${FIRST}_m1.rrd ]]; then
    echo "[object_map] step 5: two settings side by side in one recording"
    "$PY" -m perception.object_map.compare "$OUT/object_map_seed${FIRST}.rrd" \
        "$OUT/sweep/m1/object_map_seed${FIRST}_m1.rrd" --names tracked naive --out "$OUT/compare_seed${FIRST}.rrd"
fi

echo "[object_map] step 6: check the files"
"$VENV/bin/rerun" rrd verify "$OUT"/*.rrd
ls -l "$OUT"
echo "[object_map] view: $PY tools/serve_recordings.py $OUT --port 9100   (README.md, section 9)"
echo "[object_map] done"
