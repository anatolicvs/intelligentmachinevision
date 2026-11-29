#!/bin/bash
# Build the colcon workspace of the ros2srrc integration outside the repository (ours).
#
#   bash integrations/ros2srrc/build_ws.sh            # build all packages, write the report
#   CLEAN=1 bash integrations/ros2srrc/build_ws.sh    # delete build/, install/, log/ first
#
# Variables:
#   ROS2SRRC_WS   work directory. Default /data/dust/group/it/crystalsfirst/aytac/ros2srrc_ws
#   JOBS          parallel packages and compile jobs. Default: SLURM_CPUS_PER_TASK, else 8
#   CLEAN         1: remove build/, install/ and log/ before the build. Default 0
#
# Inputs:  $ROS2SRRC_WS/src (written by install_env.sh): a link to third_party/ros2srrc and 4 clones.
# Outputs: $ROS2SRRC_WS/build, $ROS2SRRC_WS/install, $ROS2SRRC_WS/log,
#          $ROS2SRRC_WS/build_report.tsv (one row for each package: built, failed or skipped).
# The script writes nothing into the repository and nothing into the conda environment.
#
# Differences to the upstream command `colcon build` (Installation.md:117):
#   --base-paths, --build-base, --install-base, --log-base   all directories are outside the repository
#   -DBUILD_TESTING=OFF   the lint dependencies ament_lint_auto and ament_lint_common stay out
#   -DCMAKE_BUILD_TYPE=Release
#   --continue-on-error   one failed package does not hide the state of the other packages
# No patched MoveIt 2 header: see check_moveit_header.sh.
# Exit status: 0 = all packages built. 1 = one or more packages failed. 2 = setup error.

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
export ROS2SRRC_NO_OVERLAY=1               # build against the conda environment only
source "$HERE/env.sh"
WS=$ROS2SRRC_WS
JOBS=${JOBS:-${SLURM_CPUS_PER_TASK:-8}}
CLEAN=${CLEAN:-0}

[[ -L $WS/src/ros2srrc ]] || { echo "[ros2srrc_build] no source link. Run: bash integrations/ros2srrc/install_env.sh" >&2; exit 2; }
if [[ $CLEAN == 1 ]]; then
    rm -rf "$WS/build" "$WS/install" "$WS/log"
fi
mkdir -p "$WS/log"
cd "$WS"

echo "[ros2srrc_build] host $(hostname), jobs $JOBS, $(g++ --version | head -n 1), $(cmake --version | head -n 1)"
echo "[ros2srrc_build] ros2srrc $(git -C "$REPO/third_party/ros2srrc" rev-parse --short HEAD)" \
     "($(git -C "$REPO/third_party/ros2srrc" rev-parse --abbrev-ref HEAD)), workspace $WS"
bash "$HERE/check_moveit_header.sh"

COLCON_LOG=$WS/log/colcon_build_console.log
set +e
MAKEFLAGS=-j$JOBS colcon --log-base "$WS/log" build \
    --base-paths "$WS/src" --build-base "$WS/build" --install-base "$WS/install" \
    --parallel-workers "$JOBS" --continue-on-error \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    > "$COLCON_LOG" 2>&1
COLCON_RC=$?
set -e
grep -E '^(Summary|  [0-9]+ package)' "$COLCON_LOG" | sed 's/^/[ros2srrc_build] colcon: /' || true
if ! grep -q '^Summary' "$COLCON_LOG"; then      # colcon stopped before the build, for example a usage error
    tail -n 5 "$COLCON_LOG" >&2
    echo "[ros2srrc_build] colcon did not start the build (exit code $COLCON_RC). Log: $COLCON_LOG" >&2
    exit 2
fi

# One row for each package. colcon writes the exit code of each package to build/NAME/colcon_build.rc.
REPORT=$WS/build_report.tsv
printf 'package\tstatus\tsource\tdetail\n' > "$REPORT"
built=0; failed=0; skipped=0
while IFS=$'\t' read -r name path _type; do
    source_dir=${path#"$WS"/src/}; source_dir=${source_dir#src/}; source_dir=${source_dir%%/*}
    rc_file=$WS/build/$name/colcon_build.rc
    if [[ -f $rc_file && $(cat "$rc_file") == 0 && -f $WS/install/$name/share/$name/package.xml ]]; then
        status=built; detail=""; built=$((built + 1))
    elif [[ -f $rc_file ]]; then
        status=failed; failed=$((failed + 1))
        detail=$(grep -m1 -hE 'error:|CMake Error|Error:' "$WS/log/latest_build/$name/stdout_stderr.log" 2>/dev/null | cut -c1-200 || true)
    else
        status=skipped; detail="not started: a dependency failed"; skipped=$((skipped + 1))
    fi
    printf '%s\t%s\t%s\t%s\n' "$name" "$status" "$source_dir" "$detail" >> "$REPORT"
done < <(colcon --log-base /dev/null list --base-paths "$WS/src" | sort)
column -t -s $'\t' "$REPORT" | sed 's/^/[ros2srrc_build] /'
echo "[ros2srrc_build] SUMMARY built $built, failed $failed, skipped $skipped (colcon exit code $COLCON_RC)"
echo "[ros2srrc_build] report $REPORT, console log $COLCON_LOG"

# The link into the submodule is read-only use. Prove it.
dirty=$(git -C "$REPO/third_party/ros2srrc" status --porcelain | wc -l)
echo "[ros2srrc_build] changed or new files in third_party/ros2srrc: $dirty"
[[ $dirty == 0 ]] || { echo "[ros2srrc_build] the build changed the submodule" >&2; exit 1; }
[[ $failed == 0 && $skipped == 0 && $COLCON_RC == 0 ]] || exit 1
echo "[ros2srrc_build] done"
