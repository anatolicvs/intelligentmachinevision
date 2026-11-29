#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxgpu
#SBATCH --constraint="A100|L40S|H100|H200"
#SBATCH --job-name=rp1_audit
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# RoboParty RP1: audit the model files in MuJoCo, evaluate the shipped ONNX policies in plain
# MuJoCo, write one Rerun recording, and check that the model runs in MuJoCo Warp.
# The physics runs on CPU cores. The GPU is for the EGL renders and for step 5.
# Guide: integrations/rp1/README.md. Digest: third_party/_digests/rp1.md.
# Submit from the repository root:
#
#   sbatch slurms/rp1_audit.sh
#   sbatch --partition=allgpu slurms/rp1_audit.sh                 # if maxgpu is at its 9-job limit
#   sbatch --export=ALL,QUICK=1 slurms/rp1_audit.sh               # smoke test, 4 minutes
#
# Variables:
#   QUICK        1: 2 s stand tests, 4 episodes of 4 s for each policy, 256 worlds. Default 0
#   EPISODES     episodes for each policy and timing. Default 20
#   SECONDS_EP   seconds of each episode. Default 10
#   NWORLD       worlds of the MuJoCo Warp check. Default 4096
#   RP1_ROOT     environment and data root. Default /data/dust/group/it/crystalsfirst/aytac/rp1
#   PYW          Python with Playwright for the browser check of the recording (optional).
#                Default /data/dust/group/it/crystalsfirst/aytac/web_viewer_check/venv/bin/python
#
# Steps: 1 tests, 2 model audit and renders, 3 policy evaluation, 4 Rerun recording, 5 MuJoCo Warp check.
# Outputs: integrations/rp1/results/{model_audit,policy_eval,mjwarp_check}.json,
#          integrations/rp1/figures/rp1_*.png, $RP1_ROOT/recordings/rp1_24dof_walk.rrd,
#          $RP1_ROOT/recordings/rp1_rerun_viewer{,_errors}.png
#          With QUICK=1 the JSON files and figures go to $RP1_ROOT/quick/ and the repository files stay.
#
# Install one time on a node with internet (login node or max-wng*):
#   bash integrations/rp1/install_env.sh

set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
RP1_ROOT=${RP1_ROOT:-/data/dust/group/it/crystalsfirst/aytac/rp1}
PY=$RP1_ROOT/venv/bin/python
INT=$REPO/integrations/rp1
QUICK=${QUICK:-0}
if [[ $QUICK == 1 ]]; then
    EPISODES=${EPISODES:-4}; SECONDS_EP=${SECONDS_EP:-4}; NWORLD=${NWORLD:-256}; AUDIT_FLAGS=(--quick)
    OUT=$RP1_ROOT/quick
else
    EPISODES=${EPISODES:-20}; SECONDS_EP=${SECONDS_EP:-10}; NWORLD=${NWORLD:-4096}; AUDIT_FLAGS=()
    OUT=$INT/results
fi
REC=$RP1_ROOT/recordings
[[ -x $PY ]] || { echo "[rp1_audit] $PY is missing. Run: bash integrations/rp1/install_env.sh" >&2; exit 2; }
[[ -f $INT/audit_models.py ]] || { echo "[rp1_audit] submit from the repository root" >&2; exit 2; }

export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=${MUJOCO_GL:-egl}
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_rp1
export RP1_ROOT
mkdir -p "$OUT" "$REC"
FAIL=0
echo "[rp1_audit] host $(hostname), job ${SLURM_JOB_ID:-local}, gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo "[rp1_audit] cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2), glibc $(ldd --version | head -1 | awk '{print $NF}')"
cd "$REPO" || exit 1

echo "[rp1_audit] step 1/5: tests"
"$PY" -m pytest "$INT/tests" -q -p no:cacheprovider || FAIL=1

echo "[rp1_audit] step 2/5: model audit and renders"
if [[ $QUICK == 1 ]]; then
    RP1_FIGURES_DIR=$OUT/figures "$PY" "$INT/audit_models.py" --render "${AUDIT_FLAGS[@]}" --out "$OUT/model_audit.json" || FAIL=1
else
    "$PY" "$INT/audit_models.py" --render --out "$OUT/model_audit.json" || FAIL=1
fi

echo "[rp1_audit] step 3/5: shipped ONNX policies in plain MuJoCo ($EPISODES episodes of $SECONDS_EP s, two timings)"
"$PY" "$INT/eval_policy.py" --all --episodes "$EPISODES" --seconds "$SECONDS_EP" --out "$OUT/policy_eval.json" || FAIL=1

echo "[rp1_audit] step 4/5: Rerun recording of one forward walk"
"$PY" "$INT/eval_policy.py" --robot rp1_24dof --config default --episodes 2 --seconds 12 \
    --trace "$REC/rp1_24dof_walk_trace.npz" || FAIL=1
"$PY" "$INT/rerun_log.py" --trace "$REC/rp1_24dof_walk_trace.npz" --out "$REC/rp1_24dof_walk.rrd" || FAIL=1
"$RP1_ROOT/venv/bin/rerun" rrd verify "$REC/rp1_24dof_walk.rrd" || FAIL=1
PYW=${PYW:-/data/dust/group/it/crystalsfirst/aytac/web_viewer_check/venv/bin/python}
if [[ -x $PYW ]]; then
    # Draw the recording in the Rerun web Viewer with headless Chrome. Look at the two pictures.
    if "$PYW" "$INT/check_recording_view.py" "$REC/rp1_24dof_walk.rrd" --shot "$REC/rp1_rerun_viewer.png" --flags egl; then
        [[ $QUICK == 1 ]] || cp "$REC/rp1_rerun_viewer.png" "$INT/figures/rp1_rerun_viewer.png"
    else
        FAIL=1
    fi
else
    echo "[rp1_audit] no Playwright environment at $PYW: the recording is not drawn in a browser"
fi

echo "[rp1_audit] step 5/5: MuJoCo Warp check with the pixi environment gpusim ($NWORLD worlds)"
source /etc/profile.d/modules.sh
module load maxwell pixi
export WARP_CACHE_PATH=$RP1_ROOT/warp_cache_gpusim
pixi run --frozen -e gpusim python "$INT/mjwarp_check.py" --variant 24dof --nworld "$NWORLD" \
    --out "$OUT/mjwarp_check.json" 2>/dev/null | grep '^\[rp1_mjwarp\]' || FAIL=1

echo "[rp1_audit] finished, status $FAIL"
exit $FAIL
