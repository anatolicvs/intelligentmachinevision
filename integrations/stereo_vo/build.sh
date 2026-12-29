#!/bin/bash
# Build the upstream ROS 2 package twin_vo (third_party/Stereo_VO/twin_vo) with colcon, outside the repository.
#
#   bash integrations/stereo_vo/build.sh
#
# Variables:
#   STEREO_VO_WS   work directory. Default $IMV_DATA/stereo_vo. The workspace is $STEREO_VO_WS/ws
#   JOBS           parallel compile jobs. Default 4: each GTSAM translation unit needs about 2 GB
#
# What it does:
#   1. Links third_party/Stereo_VO/twin_vo into $STEREO_VO_WS/ws/src. colcon builds out of source,
#      so no file is written into the submodule.
#   2. Runs colcon build in Release mode. Products: kitti_runner (no ROS), stereo_vo_node, kitti_reader.
#   3. Prints the path of each program.

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
export STEREO_VO_NO_OVERLAY=1
# shellcheck source=integrations/stereo_vo/env.sh
source "$HERE/env.sh"
JOBS=${JOBS:-4}
WS=$STEREO_VO_WS/ws

[[ -f $REPO/third_party/Stereo_VO/twin_vo/package.xml ]] || {
    echo "[stereo_vo_build] third_party/Stereo_VO is empty. Run: git submodule update --init third_party/Stereo_VO" >&2
    exit 2
}
mkdir -p "$WS/src"
ln -sfn "$REPO/third_party/Stereo_VO/twin_vo" "$WS/src/twin_vo"
echo "[stereo_vo_build] twin_vo at $(git -C "$REPO/third_party/Stereo_VO" rev-parse --short HEAD)"

cd "$WS"
set +u
MAKEFLAGS=-j$JOBS colcon build --packages-select twin_vo --event-handlers console_direct+ \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
set -u
for exe in kitti_runner stereo_vo_node kitti_reader; do
    ls -l "$WS/install/twin_vo/lib/twin_vo/$exe"
done
