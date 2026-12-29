#!/usr/bin/env bash
# Gets the released Unreal environment "Blocks" (Linux, 0.9 GB download, 1.3 GB unpacked).
# Only the camera experiment needs it. It draws off-screen on one GPU through Vulkan.
#
#   bash integrations/project_airsim/get_blocks.sh
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
P=$IMV_DATA/project_airsim
VERSION=1.1.0
SHA256=b2632f3749791ce407ba1520136d28547e8a4116fbe49b082a65076f37fd627a
ZIP=$P/downloads/Blocks-Linux-$VERSION.zip

mkdir -p "$P/downloads"
if [[ ! -f "$ZIP" ]]; then
  curl -L --fail -o "$ZIP.part" "https://github.com/iamaisim/ProjectAirSim/releases/download/v$VERSION/Blocks-Linux-$VERSION.zip"
  mv "$ZIP.part" "$ZIP"
fi
echo "$SHA256  $ZIP" | sha256sum --check
if [[ ! -f "$P/blocks/Blocks.sh" ]]; then
  mkdir -p "$P/blocks"
  python3 -m zipfile -e "$ZIP" "$P/blocks"
  chmod +x "$P/blocks/Blocks.sh"
fi
echo "ready: $P/blocks/Blocks.sh"
