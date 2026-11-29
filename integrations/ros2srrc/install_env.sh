#!/bin/bash
# Install the pixi environment and the extra source packages of the ros2srrc integration (ours).
# Run one time on a node with internet (login node or max-wng*). About 11 GB, 2 to 3 minutes.
#
#   bash integrations/ros2srrc/install_env.sh
#
# Variables:
#   ROS2SRRC_WS   work directory. Default /data/dust/group/it/crystalsfirst/aytac/ros2srrc_ws
#
# What it does:
#   1. Copies pixi.toml and pixi.lock to $ROS2SRRC_WS/env. pixi writes .pixi/ next to the manifest,
#      thus the manifest copy keeps the environment (11 GB) out of the repository.
#   2. Runs `pixi install --frozen` there: the exact packages of pixi.lock, conda packages only.
#   3. Clones the 4 extra source repositories of sources.tsv into $ROS2SRRC_WS/src, each at its commit.
#   4. Links third_party/ros2srrc into $ROS2SRRC_WS/src. The link is read-only use: no file is
#      written into the submodule.
# The script needs no sudo. It changes no file inside the conda environment.

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
ROS2SRRC_WS=${ROS2SRRC_WS:-/data/dust/group/it/crystalsfirst/aytac/ros2srrc_ws}

source /etc/profile.d/modules.sh
module load maxwell pixi >/dev/null 2>&1
mkdir -p "$ROS2SRRC_WS/env" "$ROS2SRRC_WS/src"

echo "[ros2srrc_env] step 1/4: manifest and lock file to $ROS2SRRC_WS/env"
cp "$HERE/pixi.toml" "$HERE/pixi.lock" "$ROS2SRRC_WS/env/"

echo "[ros2srrc_env] step 2/4: pixi install --frozen ($(pixi --version))"
( cd "$ROS2SRRC_WS/env" && pixi install --frozen --manifest-path "$ROS2SRRC_WS/env/pixi.toml" )

echo "[ros2srrc_env] step 3/4: extra source packages"
while IFS=$'\t' read -r name url branch commit license; do
    [[ -z $name || $name == \#* ]] && continue
    dir=$ROS2SRRC_WS/src/$name
    if [[ ! -d $dir/.git ]]; then
        git clone --quiet --branch "$branch" "$url" "$dir"
    fi
    if [[ $(git -C "$dir" rev-parse HEAD) != "$commit" ]]; then
        git -C "$dir" fetch --quiet origin "$branch"
        git -C "$dir" checkout --quiet --detach "$commit"
    fi
    echo "[ros2srrc_env] $name $(git -C "$dir" rev-parse --short HEAD) ($branch, $license)"
done < "$HERE/sources.tsv"

echo "[ros2srrc_env] step 4/4: link the submodule"
[[ -f $REPO/third_party/ros2srrc/ros2srrc_execution/package.xml ]] || {
    echo "[ros2srrc_env] third_party/ros2srrc is empty. Run: git submodule update --init third_party/ros2srrc" >&2
    exit 2
}
ln -sfn "$REPO/third_party/ros2srrc" "$ROS2SRRC_WS/src/ros2srrc"
echo "[ros2srrc_env] ros2srrc $(git -C "$REPO/third_party/ros2srrc" rev-parse --short HEAD)" \
     "($(git -C "$REPO/third_party/ros2srrc" rev-parse --abbrev-ref HEAD))"

# Print the versions that matter. The numbers come from the installed environment.
META=$ROS2SRRC_WS/env/.pixi/envs/default/conda-meta
for pkg in python ros2-rclcpp ros2-moveit-core ros2-pilz-industrial-motion-planner ros2-controller-manager \
           ros2-joint-trajectory-controller ros2-gz-ros2-control ros2-ros-gz-sim gz-sim8 \
           ros2-rmw-cyclonedds-cpp ros2-rmw-fastrtps-cpp gxx cmake; do
    file=$(ls "$META" | grep -E "^$pkg-[0-9]" | head -n 1 || true)
    echo "[ros2srrc_env] ${file%.json}"
done
echo "[ros2srrc_env] done: $ROS2SRRC_WS ($(du -sh "$ROS2SRRC_WS/env/.pixi" | cut -f1) environment)"
