#!/bin/bash
# Build plain_slam_ros2 with colcon in the pixi environment `ros`, outside the repository.
# Run from the repository root, inside the environment:
#
#   source /etc/profile.d/modules.sh && module load maxwell pixi
#   pixi run --frozen -e ros bash integrations/plain_slam/build_ws.sh
#
# Variables:
#   PLAIN_SLAM_WS   workspace. Default /data/dust/group/it/crystalsfirst/aytac/plain_slam_ws
#   JOBS            compiler processes. Default 8
#   FORCE           1 builds again even if the installed nodes belong to this commit. Default 0
#
# The workspace holds src/plain_slam_ros2 (a link to the submodule), build/, install/ and log/.
# colcon writes nothing into the repository: the script changes to the workspace first.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
WS=${PLAIN_SLAM_WS:-/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws}
JOBS=${JOBS:-8}
FORCE=${FORCE:-0}
SRC=$REPO/third_party/plain_slam_ros2
[[ -f $SRC/package.xml ]] || { echo "[plain_slam_build] submodule is missing: $SRC" >&2; exit 2; }
[[ -n ${CONDA_PREFIX:-} ]] || { echo "[plain_slam_build] run inside: pixi run --frozen -e ros" >&2; exit 2; }

COMMIT=$(git -C "$SRC" rev-parse HEAD)
STAMP=$WS/install/plain_slam_ros2/.built_commit
NODES=$WS/install/plain_slam_ros2/lib/plain_slam_ros2
if [[ $FORCE != 1 && -x $NODES/lio_3d_node && -x $NODES/slam_3d_node && -f $STAMP && $(cat "$STAMP") == "$COMMIT" ]]; then
    echo "[plain_slam_build] up to date: commit ${COMMIT:0:7}, nodes in $NODES"
    exit 0
fi

mkdir -p "$WS/src"
ln -sfn "$SRC" "$WS/src/plain_slam_ros2"
cd "$WS"
export COLCON_LOG_PATH=$WS/log
export MAKEFLAGS=-j$JOBS
# CMakeLists.txt:152 gives the target lidar_lidar_calibration_node only ${EIGEN3_INCLUDE_DIRS}.
# The Eigen 5 package of conda-forge sets no such variable: "fatal error: Eigen/Core: No such file".
# The other three targets get the Eigen path from tf2_eigen. Thus the variable is set here.
START=$(date +%s)
colcon build --packages-select plain_slam_ros2 --parallel-workers 1 \
    --event-handlers console_cohesion+ \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
                 -DEIGEN3_INCLUDE_DIRS="$CONDA_PREFIX/include/eigen3"
echo "$COMMIT" > "$STAMP"
echo "[plain_slam_build] built commit ${COMMIT:0:7} in $(( $(date +%s) - START )) s"
ls -la "$NODES"
