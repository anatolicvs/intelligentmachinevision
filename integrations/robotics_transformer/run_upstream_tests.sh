#!/bin/bash
# Run the unit tests of the upstream RT-1 code (third_party/robotics_transformer, 10 *_test.py files) with pytest (ours).
# CPU only. The submodule stays clean: .pyc files, temp folders and the test policy go to $RT1_HOME.
#
#   bash integrations/robotics_transformer/run_upstream_tests.sh [OUT_JSON]
#
# Default OUT_JSON: integrations/robotics_transformer/results/upstream_tests.json (counts, no host names).
# The JUnit XML file goes to $RT1_HOME/results/upstream_pytest_junit.xml. It holds the host name: keep it out of git.
# The upstream README commands do not work: "python -m robotics_transformer.tokenizers.action_tokenizer.test"
# names no module (the module is action_tokenizer_test), and "bazel test ..." finds no BUILD file.
#
# Variables: RT1_HOME (default $IMV_DATA/robotics_transformer), the folder of install_env.sh.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel) || exit 1
# shellcheck source=tools/env.sh
source "$REPO/tools/env.sh"
RT1_HOME=${RT1_HOME:-$IMV_DATA/robotics_transformer}
RT1_SRC=$REPO/third_party/robotics_transformer
PY=$RT1_HOME/venv/bin/python
OUT=${1:-$HERE/results/upstream_tests.json}
XML=$RT1_HOME/results/upstream_pytest_junit.xml
TMP=$RT1_HOME/tmp/upstream_tests
[[ -x $PY ]] || { echo "[rt1_tests] $PY is missing. Run: bash integrations/robotics_transformer/install_env.sh" >&2; exit 2; }

rm -rf "$TMP" && mkdir -p "$TMP" "$RT1_HOME/results"
START=$(date +%s)
# third_party/ has no __init__.py, so pytest imports the tests as robotics_transformer.* from the submodule root.
(cd "$RT1_SRC" && env CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=2 PYTHONPYCACHEPREFIX="$RT1_HOME/pycache" \
  TMPDIR="$TMP" TEST_TMPDIR="$TMP" RT1_TEST_TMP="$TMP" PYTHONPATH="$HERE/plugins" \
  "$PY" -m pytest -p no:cacheprovider -p rt1_pytest_tmp --rootdir="$RT1_SRC" -q -rfEs --durations=5 \
  --junitxml="$XML")
RC=$?
WALL=$(($(date +%s) - START))
DIRTY=$(git -C "$RT1_SRC" status --porcelain --ignored | wc -l)
echo "[rt1_tests] pytest exit code $RC, $WALL s wall time"
echo "[rt1_tests] submodule: $DIRTY new, changed or ignored files (must be 0)"
VERSIONS=$("$PY" -I -c 'import json, platform; from importlib.metadata import version as v
print(json.dumps({"python": platform.python_version(), **{n: v(n) for n in ("tensorflow", "tf-agents", "tensorflow-probability", "numpy", "pytest")}}))')
"$PY" -I "$HERE/test_report.py" "$XML" "$OUT" --label upstream_rt1 \
  --extra "{\"pytest_exit_code\": $RC, \"wall_seconds\": $WALL, \"submodule_files_changed\": $DIRTY, \"versions\": $VERSIONS}"
REPORT=$?
rm -rf "$TMP"
[[ $RC -eq 0 && $REPORT -eq 0 && $DIRTY -eq 0 ]]
