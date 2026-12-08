#!/bin/bash
# Report if the ros2srrc build needs the patched MoveIt 2 header of upstream (ours). Read-only.
#
#   bash integrations/ros2srrc/check_moveit_header.sh
#
# Upstream patch (third_party/ros2srrc/include/README.md:17, Installation.md:39):
#   copy include/move_group_interface_improved.h into the MoveIt 2 include directory.
#   The file adds one line to class MoveGroupInterface: `inline MoveGroupInterface(){}` (line 149).
#   With this empty constructor, a source file can hold the object as a global variable.
# The script checks three facts and changes no file:
#   1. Does a source file of the checked-out branch include move_group_interface_improved.h?
#   2. Does a source file declare a global MoveGroupInterface object (not a pointer)?
#   3. Does the MoveIt 2 header of the conda environment have an empty constructor?
# Exit status: 0 = no patch necessary. 1 = the sources need the patch. 2 = setup error.

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
# shellcheck source=tools/env.sh
source "$REPO/tools/env.sh"
ROS2SRRC_WS=${ROS2SRRC_WS:-$IMV_DATA/ros2srrc_ws}
SRC=$REPO/third_party/ros2srrc
PREFIX=$ROS2SRRC_WS/env/.pixi/envs/default
HEADER=$PREFIX/include/moveit_ros_planning_interface/moveit/move_group_interface/move_group_interface.hpp
[[ -f $HEADER ]] || { echo "[moveit_header] missing: $HEADER" >&2; exit 2; }

CODE=(--include=*.cpp --include=*.h --include=*.hpp)
count() {  # count PATTERN DIR...: number of matching lines. grep exits with 1 for "no match".
    local pattern=$1; shift
    { grep -rnE "${CODE[@]}" "$pattern" "$@" || true; } | wc -l
}
includes=$(count 'include.*move_group_interface_improved' "$SRC/ros2srrc_execution" "$SRC/multi-arm")
globals=$(count '^[[:space:]]*moveit::planning_interface::MoveGroupInterface[[:space:]]+[A-Za-z_]+;' \
          "$SRC/ros2srrc_execution" "$SRC/multi-arm")
pointers=$(count 'std::unique_ptr<moveit::planning_interface::MoveGroupInterface>' "$SRC/ros2srrc_execution")
# `~MoveGroupInterface();` is the destructor: the pattern must not match it.
if grep -qE '(^|[^~A-Za-z_])MoveGroupInterface\(\)[[:space:]]*(\{|;|=)' "$HEADER"; then conda_ctor=yes; else conda_ctor=no; fi
upstream_line=$(grep -n 'inline MoveGroupInterface(){}' "$SRC/include/move_group_interface_improved.h" | cut -d: -f1)
version=$(ls "$PREFIX/conda-meta" | grep -E '^ros2-moveit-ros-planning-interface-[0-9]' | sed 's/\.json$//')

echo "[moveit_header] branch $(git -C "$SRC" rev-parse --abbrev-ref HEAD), commit $(git -C "$SRC" rev-parse --short HEAD)"
echo "[moveit_header] conda package: $version"
echo "[moveit_header] upstream patch: line $upstream_line of include/move_group_interface_improved.h"
echo "[moveit_header] source lines that include move_group_interface_improved.h: $includes"
echo "[moveit_header] global MoveGroupInterface objects: $globals"
echo "[moveit_header] std::unique_ptr<MoveGroupInterface> declarations: $pointers"
echo "[moveit_header] empty constructor in the conda header: $conda_ctor"
if [[ $includes == 0 && $globals == 0 ]]; then
    echo "[moveit_header] RESULT: no patch necessary. The conda environment stays unchanged."
    exit 0
fi
echo "[moveit_header] RESULT: the sources need the patched header. Do not edit the conda environment by hand."
exit 1
