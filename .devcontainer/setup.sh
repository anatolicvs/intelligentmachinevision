#!/usr/bin/env bash
# Post-create step of the dev container and the GitHub Codespace (ours).
# It installs pixi.
# The pixi environments of the lessons install on their first `pixi run`: the default one holds torch and is large.
#
#   bash .devcontainer/setup.sh          # the container runs it once, after the clone
#
# PIXI_VERSION: the pixi release to install (default 0.83.0: it wrote pixi.lock, lock format 7; older pixi cannot read it).
set -euo pipefail
PIXI_VERSION=${PIXI_VERSION:-0.83.0}
export PATH="$HOME/.pixi/bin:$PATH"
if ! command -v pixi >/dev/null 2>&1; then
  curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION="v$PIXI_VERSION" PIXI_NO_PATH_UPDATE=1 bash
fi
pixi --version
# Later terminals: pixi on PATH.
if ! grep -q "added by .devcontainer/setup.sh" "$HOME/.bashrc" 2>/dev/null; then
  cat >> "$HOME/.bashrc" <<'RC'
# pixi (added by .devcontainer/setup.sh)
export PATH="$HOME/.pixi/bin:$PATH"
RC
fi
echo "[setup] done. Open a new terminal and run a lesson: pixi run --frozen -e pora mr-status"
