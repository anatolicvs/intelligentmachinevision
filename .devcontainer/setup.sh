#!/usr/bin/env bash
# Post-create step of the dev container and the GitHub Codespace (ours).
# It installs pixi and builds the environment of interactive_math/ (marimo, numpy, matplotlib).
# The pixi environments of the lessons install on their first `pixi run`: the default one holds torch and is large.
#
#   bash .devcontainer/setup.sh          # the container runs it once, after the clone
#
# PIXI_VERSION: the pixi release to install (default 0.83.0: it wrote pixi.lock, lock format 7; older pixi cannot read it).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PIXI_VERSION=${PIXI_VERSION:-0.83.0}
export PATH="$HOME/.pixi/bin:$PATH"
if ! command -v pixi >/dev/null 2>&1; then
  curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION="v$PIXI_VERSION" PIXI_NO_PATH_UPDATE=1 bash
fi
pixi --version
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
bash "$REPO/interactive_math/install_env.sh"
# Later terminals: pixi and the notebook environment on PATH (IMV_DATA defaults to $HOME/imv_data, as in tools/env.sh).
if ! grep -q "added by .devcontainer/setup.sh" "$HOME/.bashrc" 2>/dev/null; then
  cat >> "$HOME/.bashrc" <<'RC'
# interactive_math (added by .devcontainer/setup.sh)
export PATH="$HOME/.pixi/bin:${IMV_DATA:-$HOME/imv_data}/interactive_math/venv/bin:$PATH"
RC
fi
echo "[setup] done. Open a notebook: marimo edit interactive_math/robotics/06_kalman_1d.py --headless --port 2718"
