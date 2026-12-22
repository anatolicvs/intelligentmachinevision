#!/bin/bash
# Install the pixi environment of the Stereo_VO integration (ours). Run one time on a node with internet.
# About 6 GB, 5 to 15 minutes on a network file system.
#
#   bash integrations/stereo_vo/install_env.sh
#
# Variables:
#   STEREO_VO_WS   work directory. Default $IMV_DATA/stereo_vo
#
# What it does:
#   1. Copies pixi.toml and pixi.lock to $STEREO_VO_WS/env. pixi writes .pixi/ next to the manifest,
#      thus the manifest copy keeps the environment out of the repository.
#   2. Runs `pixi install --frozen` there: the exact packages of pixi.lock, conda packages only.
#   3. Prints the versions that matter.
# The script needs no sudo. It writes no file into third_party/Stereo_VO.

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
# shellcheck source=tools/env.sh
source "$REPO/tools/env.sh"
STEREO_VO_WS=${STEREO_VO_WS:-$IMV_DATA/stereo_vo}

mkdir -p "$STEREO_VO_WS/env"
echo "[stereo_vo_env] step 1/3: manifest and lock file to $STEREO_VO_WS/env"
cp "$HERE/pixi.toml" "$HERE/pixi.lock" "$STEREO_VO_WS/env/"

echo "[stereo_vo_env] step 2/3: pixi install --frozen ($(pixi --version))"
( cd "$STEREO_VO_WS/env" && pixi install --frozen --manifest-path "$STEREO_VO_WS/env/pixi.toml" )

echo "[stereo_vo_env] step 3/3: versions"
META=$STEREO_VO_WS/env/.pixi/envs/default/conda-meta
for pkg in python gtsam libopencv eigen libboost ros2-rclcpp ros2-cv-bridge ros2-rmw-cyclonedds-cpp cmake; do
    f=$(ls "$META/$pkg"-[0-9]*.json 2>/dev/null | head -n 1) || true
    if [[ -n $f ]]; then
        echo "[stereo_vo_env] $(basename "$f" .json)"
    else
        echo "[stereo_vo_env] $pkg: not installed"
    fi
done
