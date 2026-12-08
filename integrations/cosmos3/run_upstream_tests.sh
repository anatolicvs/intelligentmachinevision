#!/bin/bash
# Run the tests of cosmos-framework that need no GPU and no model (ours).
#
#   bash integrations/cosmos3/run_upstream_tests.sh           # all shards
#   SHARDS="rest" bash integrations/cosmos3/run_upstream_tests.sh
#
# Selection: the markers "L0" and "CPU" of third_party/cosmos-framework/.pytest.toml:22-25.
# The upstream CI runs `-m L0` on one H200 node and ignores cosmos_framework/posttrain
# (.github/workflows/gpu-tests.yml:494-496). We add "and CPU" and run on a node without GPU.
# One more run has no marker filter: tools/compute_action_stats_test.py (the action statistics tool).
#
# Where: a copy of the tracked files in $COSMOS_ROOT/src, so pytest writes nothing into the submodule.
# How: one pytest process for each shard, all at the same time. pytest-xdist is not possible on a CPU node:
# conftest.py:90-104 asks each xdist worker for one GPU.
# HF_HUB_OFFLINE=1: a test that tries to download a model fails at once. It then counts as "needs a model".
# NPP: torchcodec with CUDA links to libnppicc.so.13 also for CPU decoding (docs/setup.md:390-393). A CPU node
# has no system CUDA libraries, and 4 test files import torchcodec without the loader of the framework
# (cosmos_framework/utils/generator/torchcodec_dependencies.py). We preload the two NPP libraries of the
# environment for the pytest processes only. docs/setup.md:427-435 gives this fix for CUDA 12.
#
# Variables:
#   MARK          marker expression. Default "L0 and CPU"
#   SHARDS        names of the shards to run. Default: all
#   TEST_TIMEOUT  seconds for one shard. Default 5400
# Outputs: $COSMOS_ROOT/logs/tests_<job>/<shard>.{log,xml}, summary.json, summary.md

set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=integrations/cosmos3/env.sh
source "$HERE/env.sh"
MARK=${MARK:-"L0 and CPU"}
TEST_TIMEOUT=${TEST_TIMEOUT:-5400}
JOB=${SLURM_JOB_ID:-local$$}
OUT=$COSMOS_ROOT/logs/tests_$JOB
WORK=${TMPDIR:-/tmp}/cosmos3_tests_$JOB
mkdir -p "$OUT" "$WORK"

declare -A SHARD_PATHS=(
    [mot]="cosmos_framework/model/generator/mot"
    [model_rest]="cosmos_framework/model --ignore=cosmos_framework/model/generator/mot"
    [inference]="cosmos_framework/inference cosmos_framework/inference2"
    [data]="cosmos_framework/data"
    [rest]="cosmos_framework/scripts cosmos_framework/utils cosmos_framework/callbacks cosmos_framework/configs cosmos_framework/checkpoint cosmos_framework/trainer cosmos_framework/tools cosmos_framework/auxiliary cosmos_framework/evaluation cosmos_framework/automl cosmos_framework/quantization cosmos_framework/simulation tests tools examples"
)
SHARDS=${SHARDS:-"mot model_rest inference data rest action_stats"}

echo "[cosmos3_tests] host $(hostname), job $JOB, marker '$MARK', shards: $SHARDS"
echo "[cosmos3_tests] GPUs visible: $(nvidia-smi -L 2>/dev/null | wc -l)"
rsync -a --delete --exclude='.git' "$COSMOS_REPO/" "$COSMOS_ROOT/src/"
cd "$COSMOS_ROOT/src" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""
NPP_DIR=$("$COSMOS_PY" -c 'from importlib.metadata import distribution; print(distribution("nvidia-npp").locate_file("nvidia/cu13/lib"))')
NPP_PRELOAD="$NPP_DIR/libnppc.so.13:$NPP_DIR/libnppicc.so.13"
echo "[cosmos3_tests] NPP preload for pytest: $NPP_PRELOAD"

START=$(date +%s)
for NAME in $SHARDS; do
    if [[ "$NAME" == "action_stats" ]]; then
        # No marker in this file, so no marker filter.
        (LD_PRELOAD="$NPP_PRELOAD" timeout --kill-after=30 "$TEST_TIMEOUT" "$COSMOS_PY" -m pytest -p no:cacheprovider -o addopts= -q --tb=short \
            --basetemp="$WORK/$NAME" --junitxml="$OUT/$NAME.xml" tools/compute_action_stats_test.py \
            > "$OUT/$NAME.log" 2>&1; echo "[cosmos3_tests] $NAME: pytest exit code $?") &
        continue
    fi
    # shellcheck disable=SC2086
    (LD_PRELOAD="$NPP_PRELOAD" timeout --kill-after=30 "$TEST_TIMEOUT" "$COSMOS_PY" -m pytest -p no:cacheprovider -o addopts= -q --tb=short \
        -m "$MARK" --ignore=cosmos_framework/posttrain --continue-on-collection-errors \
        --basetemp="$WORK/$NAME" --junitxml="$OUT/$NAME.xml" ${SHARD_PATHS[$NAME]} \
        > "$OUT/$NAME.log" 2>&1; echo "[cosmos3_tests] $NAME: pytest exit code $?") &
done
wait
echo "[cosmos3_tests] all shards done in $(( $(date +%s) - START )) s"

XML=()
for NAME in $SHARDS; do
    XML+=("$OUT/$NAME.xml")
    tail -3 "$OUT/$NAME.log" | sed "s/^/[cosmos3_tests] $NAME: /"
done
"$COSMOS_PY" -I "$HERE/junit_summary.py" --json "$OUT/summary.json" "${XML[@]}" | tee "$OUT/summary.md"
CODE=${PIPESTATUS[0]}
rm -rf "${WORK:?}"
echo "[cosmos3_tests] submodule: $(git -C "$COSMOS_REPO" status --porcelain --ignored | wc -l) changed, new or ignored files (must be 0)"
echo "[cosmos3_tests] results in $OUT, exit code $CODE"
exit "$CODE"
