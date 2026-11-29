#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxcpu
#SBATCH --job-name=cosmos3_tests
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Cosmos 3 (third_party/_digests/cosmos-framework.md), step b: the tests of cosmos-framework that need
# no GPU and no model, on a CPU node. Then the tests of our integration (integrations/cosmos3/tests).
#   1. integrations/cosmos3/run_upstream_tests.sh: pytest -m "L0 and CPU", cosmos_framework/posttrain ignored,
#      in 5 shards at the same time, plus tools/compute_action_stats_test.py,
#   2. our tests with the same Python.
# Submit from the repository root:
#
#   sbatch slurms/cosmos3_tests.sh
#   sbatch --export=ALL,SHARDS="rest action_stats" slurms/cosmos3_tests.sh      # 2 shards only
#
# No GPU: this is the point of the job. The partition has no GPU nodes, so the script needs no constraint.
# This script does not use pixi. It uses the environment of integrations/cosmos3/install_env.sh.
#
# Install one time (login node or any node with internet):
#   bash integrations/cosmos3/install_env.sh
#
# Variables:
#   COSMOS_ROOT   Default /data/dust/group/it/crystalsfirst/aytac/cosmos
#   MARK          marker expression of the upstream tests. Default "L0 and CPU"
#   SHARDS        Default "mot model_rest inference data rest action_stats"
#   TEST_TIMEOUT  seconds for one shard. Default 5400. `timeout` stops a stalled shard, so the job ends itself.
#   RUN_OURS      1 (default) runs integrations/cosmos3/tests, 0 skips them
# Outputs: $COSMOS_ROOT/logs/tests_<job>/{<shard>.log,<shard>.xml,summary.json,summary.md,ours.log}
#          integrations/cosmos3/results/tests_<job>.{json,md} and tests_<job>_ours.txt (copies)
#
# The tests run in a copy of the submodule ($COSMOS_ROOT/src). The submodule itself stays clean.
# HF_HUB_OFFLINE=1 is set for the upstream tests: no test can download a model.

set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
RUN_OURS=${RUN_OURS:-1}
JOB=${SLURM_JOB_ID:-local}
# shellcheck source=integrations/cosmos3/env.sh
source "$REPO/integrations/cosmos3/env.sh"

echo "[cosmos3_tests] host $(hostname), job $JOB, $(nproc) CPUs, $(ldd --version | head -1)"
echo "[cosmos3_tests] cosmos-framework commit $(git -C "$COSMOS_REPO" rev-parse HEAD)"

bash "$REPO/integrations/cosmos3/run_upstream_tests.sh"
UPSTREAM=$?
echo "[cosmos3_tests] upstream tests exit code $UPSTREAM"

OURS=0
if [[ "$RUN_OURS" == "1" ]]; then
    cd "$REPO" || exit 1
    "$COSMOS_PY" -m pytest -q -p no:cacheprovider -o addopts= -c /dev/null --rootdir "$REPO/integrations/cosmos3" \
        "$REPO/integrations/cosmos3/tests" 2>&1 | tee "$COSMOS_ROOT/logs/tests_$JOB/ours.log" | tail -15
    OURS=${PIPESTATUS[0]}
    echo "[cosmos3_tests] our tests exit code $OURS"
fi
# Keep the two summary files in the repository: they are the evidence of the lesson.
mkdir -p "$REPO/integrations/cosmos3/results"
cp "$COSMOS_ROOT/logs/tests_$JOB/summary.json" "$REPO/integrations/cosmos3/results/tests_$JOB.json"
cp "$COSMOS_ROOT/logs/tests_$JOB/summary.md" "$REPO/integrations/cosmos3/results/tests_$JOB.md"
[[ "$RUN_OURS" == "1" ]] && tail -1 "$COSMOS_ROOT/logs/tests_$JOB/ours.log" > "$REPO/integrations/cosmos3/results/tests_${JOB}_ours.txt"
echo "[cosmos3_tests] done"
# Exit code 1 = one or more tests failed or had an error. The lesson lists the known ones.
exit $(( UPSTREAM != 0 || OURS != 0 ))
