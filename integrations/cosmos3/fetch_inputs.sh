#!/bin/bash
# Fetch the three media files of the upstream robot examples (ours). 1.9 MB, no token.
#
#   bash integrations/cosmos3/fetch_inputs.sh
#
# The upstream input files name these URLs (third_party/cosmos-framework/inputs/omni/action_policy_robot.json:13-14,
# inputs/reasoner/reasoner_image.json:4). The commit in the URL pins the content.
# We keep local copies, so a Slurm job downloads nothing. Target: $COSMOS_ROOT/inputs/assets.
#
# | File | Content |
# |---|---|
# | bridge_20260501_0.mp4 | 17 frames, 640 x 480, 5 frames for each second: a WidowX arm of the Bridge data |
# | bridge_20260501_0.json | 16 actions x 10 numbers: position (3), rotation as 6 numbers, gripper (1) |
# | robot_153.jpg | 1280 x 720 image of two robot arms at a table, for the reasoner |

set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=integrations/cosmos3/env.sh
source "$HERE/env.sh"
BASE=https://github.com/nvidia-cosmos/cosmos-dependencies/raw/2b17a2413bd86b2cf9b03823637108851e4ddf2d/inputs
ASSETS=$COSMOS_ROOT/inputs/assets
mkdir -p "$ASSETS"
cd "$ASSETS"

fetch() {   # relative URL, expected SHA-256
    local name
    name=$(basename "$1")
    if [[ ! -s $name ]]; then
        curl -sSL --max-time 180 -o "$name" "$BASE/$1"
    fi
    echo "$2  $name" | sha256sum --check --quiet || { echo "[fetch_inputs] wrong content: $name" >&2; exit 1; }
    echo "[fetch_inputs] $name $(stat -c %s "$name") bytes"
}
fetch action/bridge_20260501_0.mp4  a86cfc81633b216891ca26dc58c72193a979c10ad72f123175fa8d61a67cdaec
fetch action/bridge_20260501_0.json 5c26b3cb84799812a70b534ad939551d2ac308fdc870ea0e66163bb52c9d61da
fetch vision/robot_153.jpg          886e6cfa8a0d6c4d96459cfe79b51c56aff4d63e1c523f8366f1771ea9c2788d
