#!/usr/bin/env bash
# Builds the upstream RUA server and its command-line client from third_party/rua.
#
#   bash integrations/rua/build_upstream.sh
#
# What it does:
#   1. Makes a tool environment outside the repository: $IMV_DATA/rua/toolenv
#      (Rust 1.100.1, a C compiler, the mold linker, protoc, libudev; all from conda-forge).
#   2. Gets the SO-101 description that the server profile needs: third_party/rua/robots/so101.
#      This is the upstream function behind `uv run rua-dev setup`. It checks each file by SHA-256.
#   3. Builds the two programs into $IMV_DATA/rua/target/debug.
# The first build takes about 7 minutes on 32 cores. A second call changes nothing.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
RUA_HOME=$IMV_DATA/rua
SRC=$REPO/third_party/rua

if [[ ! -f "$SRC/Cargo.toml" ]]; then
  echo "third_party/rua is missing. Run: git submodule update --init third_party/rua" >&2
  exit 1
fi

mkdir -p "$RUA_HOME/toolenv" "$RUA_HOME/cargo-home"
cat > "$RUA_HOME/toolenv/pixi.toml" <<'TOML'
[workspace]
name = "rua-toolenv"
channels = ["conda-forge"]
platforms = ["linux-64"]

[dependencies]
rust = "1.100.1.*"
c-compiler = "*"
cxx-compiler = "*"
mold = "*"
pkg-config = "*"
libudev = "*"
libprotobuf = "*"
cmake = "*"
make = "*"
clangdev = "*"
TOML
(cd "$RUA_HOME/toolenv" && pixi install)

(cd "$REPO" && pixi run --frozen -e pora python - <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, "third_party/rua/tooling")
from rua_dev.robot_assets import prepare_robot_assets

files = prepare_robot_assets(Path("third_party/rua").resolve())
print(f"robot description: {len(files)} files in third_party/rua/robots/so101")
PY
)

(cd "$RUA_HOME/toolenv" && pixi run bash -c "cd '$SRC' && CARGO_HOME='$RUA_HOME/cargo-home' \
  CARGO_TARGET_DIR='$RUA_HOME/target' cargo build --locked -p hebbian-rua-server -p hebbian-rua")

echo "Built. Set these two variables before the demo and the live tests:"
echo "  export RUA_SERVER=$RUA_HOME/target/debug/hebbian-rua-server"
echo "  export RUA_CLI=$RUA_HOME/target/debug/hebbian-rua"
