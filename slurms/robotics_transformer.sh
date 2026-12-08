#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --job-name=robotics_transformer
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# RT-1 (google-research/robotics_transformer, third_party/robotics_transformer) on one CPU node:
# the upstream unit tests, our tokenizer parity tests, a check of the 3 released checkpoints, and their inference
# on defined observations and on 8 real Open X-Embodiment frames. No GPU: TensorFlow 2.11 runs on CPU here.
# Guide: integrations/robotics_transformer/README.md. Digest: third_party/_digests/robotics_transformer.md.
# Submit from the repository root:
#
#   tools/submit.sh slurms/robotics_transformer.sh
#   tools/submit.sh --export=ALL,RT1_HOME=$IMV_DATA/robotics_transformer_env slurms/robotics_transformer.sh
#
# Variables:
#   RT1_HOME   the folder of install_env.sh. Default $IMV_DATA/robotics_transformer
#   STEPS      steps of each defined episode. Default 8 (the 6-step window fills, then shifts)
#   OXE_ROOT   the LeRobot dataset for the real frames. Default $IMV_DATA/oxe/utokyo_xarm_pick_and_place.
#              If it is absent, step 6 is skipped.
#
# Steps: 1 environment check, 2 upstream tests, 3 our tests, 4 checkpoint files and network structure,
#        5 checkpoint inference, 6 real frames, 7 disk sizes and the submodule check.
# Run time, CPUs and memory of the last job: integrations/robotics_transformer/README.md, section Verification.
# Outputs: integrations/robotics_transformer/results/*.json (no host names, no absolute paths).
#          $RT1_HOME/results/*_junit.xml and $RT1_HOME/oxe/ (frames and embedding).
#
# The job needs no internet. Prepare these once on a node with internet, from the repository root:
#   bash integrations/robotics_transformer/install_env.sh
#   pixi install --frozen -e default
#   pixi install --frozen -e pora
#   pixi install --frozen -e media
#   the use_embed.py command of the README (Quickstart): it fills $RT1_HOME/tfhub_cache

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
RT1_HOME=${RT1_HOME:-$IMV_DATA/robotics_transformer}
STEPS=${STEPS:-8}
OXE_ROOT=${OXE_ROOT:-$IMV_DATA/oxe/utokyo_xarm_pick_and_place}
INT=$REPO/integrations/robotics_transformer
OUT=$INT/results
PY=$RT1_HOME/venv/bin/python
[[ -x $PY ]] || { echo "[rt1_job] $PY is missing. Run: bash integrations/robotics_transformer/install_env.sh" >&2; exit 2; }
export RT1_HOME CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=2 PYTHONPYCACHEPREFIX=$RT1_HOME/pycache
export TFHUB_CACHE_DIR=$RT1_HOME/tfhub_cache
mkdir -p "$OUT" "$RT1_HOME/results" "$RT1_HOME/oxe"
cd "$REPO" || exit 1
FAIL=0
echo "[rt1_job] host $(hostname), job ${SLURM_JOB_ID:-local}, $(nproc) CPUs, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"

echo "[rt1_job] step 1/7: environment check"
bash "$INT/install_env.sh" check || FAIL=1

echo "[rt1_job] step 2/7: upstream unit tests"
bash "$INT/run_upstream_tests.sh" "$OUT/upstream_tests.json" || FAIL=1

echo "[rt1_job] step 3/7: our tests, in the RT-1 environment and in the default pixi environment"
TESTS=(integrations/robotics_transformer/tests vla/tests/test_rt_action_tokens.py)
"$PY" -m pytest -q -p no:cacheprovider -rs --junitxml="$RT1_HOME/results/our_tests_rt1_env_junit.xml" "${TESTS[@]}" || FAIL=1
"$PY" -I "$INT/test_report.py" "$RT1_HOME/results/our_tests_rt1_env_junit.xml" "$OUT/our_tests_rt1_env.json" --label ours_rt1_env || FAIL=1
PYTHONDONTWRITEBYTECODE=1 pixi run --frozen python -m pytest -q -p no:cacheprovider -rs \
  --junitxml="$RT1_HOME/results/our_tests_pixi_junit.xml" "${TESTS[@]}" || FAIL=1
"$PY" -I "$INT/test_report.py" "$RT1_HOME/results/our_tests_pixi_junit.xml" "$OUT/our_tests_pixi.json" --label ours_pixi_default || FAIL=1

echo "[rt1_job] step 4/7: checkpoint files (writer version, every tensor read) and network structure"
"$PY" "$INT/inspect_checkpoints.py" "$OUT/inspect_checkpoints.json" || FAIL=1
"$PY" "$INT/checkpoint_architecture.py" "$OUT/checkpoint_architecture.json" || FAIL=1
"$PY" "$INT/network_checks.py" "$OUT/network_checks.json" || FAIL=1

echo "[rt1_job] step 5/7: inference of the 3 checkpoints ($STEPS steps; zeros, noise, noise_wide; open-source restore)"
for CKPT in rt1main rt1simreal rt1multirobot; do
  "$PY" "$INT/checkpoint_infer.py" --checkpoint "$CKPT" --steps "$STEPS" --open-source --out "$OUT/infer_$CKPT.json" || FAIL=1
done

echo "[rt1_job] step 6/7: rt1main on 8 real frames of $(basename "$OXE_ROOT")"
if [[ -f $OXE_ROOT/meta/info.json ]]; then
  META=$RT1_HOME/oxe/episode0_meta.json
  FRAMES=$RT1_HOME/oxe/episode0_frames.npz
  pixi run --frozen -e pora python -B "$INT/oxe_frames.py" meta --root "$OXE_ROOT" --out "$META" || FAIL=1
  pixi run --frozen -e media python -B "$INT/oxe_frames.py" frames --root "$OXE_ROOT" --meta "$META" --out "$FRAMES" || FAIL=1
  TASK=$("$PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["task"])' "$META")
  "$PY" "$INT/use_embed.py" "$TASK" "$RT1_HOME/oxe/episode0_task_embedding.npy" "$OUT/use_embedding_oxe_task.json" || FAIL=1
  "$PY" "$INT/checkpoint_infer.py" --checkpoint rt1main --kinds "" --frames "$FRAMES" --open-source \
    --embedding "$RT1_HOME/oxe/episode0_task_embedding.npy" --instruction "$TASK" --out "$OUT/infer_rt1main_oxe.json" || FAIL=1
else
  echo "[rt1_job] $OXE_ROOT is absent: step 6 skipped"
fi

echo "[rt1_job] step 7/7: disk sizes; the submodule must stay clean"
"$PY" -I "$INT/disk_usage.py" "$OUT/disk_usage.json" --submodule --rt1-home "$RT1_HOME" || FAIL=1
DIRTY=$(git -C "$REPO/third_party/robotics_transformer" status --porcelain --ignored | wc -l)
echo "[rt1_job] submodule: $DIRTY new, changed or ignored files"
[[ $DIRTY -eq 0 ]] || FAIL=1

echo "[rt1_job] finished, status $FAIL"
exit $FAIL
