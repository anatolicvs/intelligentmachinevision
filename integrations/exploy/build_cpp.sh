#!/bin/bash
# Build and test the exploy C++ controller outside the submodule (ours).
#
#   bash integrations/exploy/build_cpp.sh            # build, run the 154 unit tests
#   bash integrations/exploy/build_cpp.sh loopback   # also run the loopback example
#
# Variables:
#   EXPLOY_ROOT   work directory. Default /data/dust/group/it/crystalsfirst/aytac/exploy
#   ONNX_FILE     file for the loopback run.
#                 Default $EXPLOY_ROOT/exports/digit_v3_flat/digit_v3_flat_policy.onnx
#   CYCLES        loopback cycles. Default 100 (the value of exploy pixi.toml:176)
#
# Why a copy: the exploy test build writes control/test/testdata/test.onnx into the source
# directory (third_party/exploy/control/CMakeLists.txt:162-163), and pixi writes .pixi/.
# The script copies the submodule to $EXPLOY_ROOT/cpp/exploy_<commit> and builds there.
# The copy uses the exploy lock file (pixi.lock) and the exploy tasks (pixi.toml:130-170).
# The first run needs internet for the conda packages (6.2 GB). Later runs need no network.

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
EXPLOY_ROOT=${EXPLOY_ROOT:-/data/dust/group/it/crystalsfirst/aytac/exploy}
ONNX_FILE=${ONNX_FILE:-$EXPLOY_ROOT/exports/digit_v3_flat/digit_v3_flat_policy.onnx}
CYCLES=${CYCLES:-100}
MODE=${1:-test}

source /etc/profile.d/modules.sh
module load maxwell pixi
export PYTHONDONTWRITEBYTECODE=1

COMMIT=$(git -C "$REPO/third_party/exploy" rev-parse --short HEAD)
WORK=$EXPLOY_ROOT/cpp/exploy_$COMMIT
mkdir -p "$WORK"
rsync -a --exclude .git --exclude .pixi --exclude build "$REPO/third_party/exploy/" "$WORK/"
cd "$WORK"

LOGS=$WORK/build_logs
mkdir -p "$LOGS"
run_logged() {  # run_logged NAME COMMAND...: write the output to a file, show it only on failure
    local name=$1; shift
    if ! "$@" > "$LOGS/$name.log" 2>&1; then
        tail -n 60 "$LOGS/$name.log" >&2
        echo "[exploy_cpp] FAILED: $name. Full log: $LOGS/$name.log" >&2
        exit 1
    fi
}

# pixi 0.83 prints a warning here: the manifest declares glibc 2.35, the node has glibc 2.34.
# No locked package needs glibc 2.35, thus the environment runs.
run_logged pixi_install pixi install --frozen -e cpp
run_logged build_cpp pixi run --frozen -e cpp build-cpp
run_logged unit_tests pixi run --frozen -e cpp build/control/exploy_test
run_logged build_example pixi run --frozen -e cpp build-cpp-example
echo "[exploy_cpp] unit tests: $(grep -E '^\[  PASSED  \]' "$LOGS/unit_tests.log" | tail -n 1)"
echo "[exploy_cpp] build and unit tests passed in $WORK"

if [[ "$MODE" == "loopback" ]]; then
    [[ -f $ONNX_FILE ]] || { echo "[exploy_cpp] no ONNX file: $ONNX_FILE" >&2; exit 2; }
    LOG=$(dirname "$ONNX_FILE")/cpp_loopback.log
    pixi run --frozen -e cpp build/examples/controller/loopback_controller_example \
        "$ONNX_FILE" --cycles "$CYCLES" --vx 0.5 > "$LOG" 2>&1
    echo "[exploy_cpp] loopback ran $CYCLES cycles, log: $LOG"
fi
