#!/usr/bin/env bash
# Build the Pelorus browser demo from the submodule third_party/pelorus into
# $PELORUS_HOME/site, outside the repository. It does what upstream web/build.sh
# does, but it writes nothing into the submodule.
#
#   integrations/pelorus/build_web.sh            build once (about 3 min the first time)
#   integrations/pelorus/build_web.sh --force    build again
#
# It installs, if missing, into $PELORUS_HOME (default $IMV_DATA/pelorus):
#   rustup stable with the wasm32-unknown-unknown target, wasm-bindgen-cli of the
#   version in Cargo.lock, the presets (codeberg stelzo/pelorus-configs) and the
#   config grammar (codeberg stelzo/ratslang). It needs clang with the wasm32
#   target for the zstd and lz4 C code (clang --print-targets lists wasm32).
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
src="$repo/third_party/pelorus"
data="${IMV_DATA:-$HOME/imv_data}"
home="${PELORUS_HOME:-$data/pelorus}"
site="$home/site"
force="${1:-}"

if [[ -f "$site/pkg/pelorus_web_bg.wasm" && "$force" != "--force" ]]; then
  echo "Site exists: $site (use --force to build again)"
  exit 0
fi
[[ -f "$src/Cargo.toml" ]] || { echo "Missing $src. Run: git submodule update --init third_party/pelorus" >&2; exit 1; }
clang --print-targets 2>/dev/null | grep -q wasm32 || { echo "clang without the wasm32 target" >&2; exit 1; }

export RUSTUP_HOME="$home/rustup" CARGO_HOME="$home/cargo" CARGO_TARGET_DIR="$home/target"
export PATH="$CARGO_HOME/bin:$home/bin:$PATH"
mkdir -p "$home/bin"

if [[ ! -x "$CARGO_HOME/bin/cargo" ]]; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o "$home/rustup-init.sh"
  sh "$home/rustup-init.sh" -y --no-modify-path --default-toolchain stable --profile minimal -t wasm32-unknown-unknown
fi
rustup target add wasm32-unknown-unknown >/dev/null

# The CLI must match the wasm-bindgen crate of Cargo.lock.
version="$(grep -A1 '^name = "wasm-bindgen"$' "$src/Cargo.lock" | sed -n 's/^version = "\(.*\)"$/\1/p')"
if ! "$home/bin/wasm-bindgen" --version 2>/dev/null | grep -q "$version"; then
  name="wasm-bindgen-${version}-$(uname -m)-unknown-linux-musl"
  curl -fsSL "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/${version}/${name}.tar.gz" \
    | tar xz -C "$home"
  install -m 755 "$home/$name/wasm-bindgen" "$home/bin/wasm-bindgen"
fi

for extra in pelorus-configs ratslang; do
  [[ -d "$home/$extra" ]] || git clone -q --depth 1 "https://codeberg.org/stelzo/$extra.git" "$home/$extra"
done

echo "rustc: $(rustc --version)"
echo "wasm-bindgen: $("$home/bin/wasm-bindgen" --version)"
(cd "$src" && cargo build -p pelorus_web --release --features webgpu --target wasm32-unknown-unknown)

rm -rf "$site.tmp" && mkdir -p "$site.tmp"
cp -r "$src"/web/{index.html,main.js,worker.js,viewer.js,rl-editor.js,benchmark.html,benchmark.js,style.css,renders} "$site.tmp/"
"$home/bin/wasm-bindgen" --target web --out-dir "$site.tmp/pkg" \
  "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/pelorus_web.wasm"
cp "$src/docs/docs/images/pelorus.svg" "$site.tmp/"
cp "$src"/docs/docs/images/favicon{,-light,-dark}.svg "$src/docs/docs/javascripts/favicon.js" "$site.tmp/"
mkdir -p "$site.tmp/fonts" "$site.tmp/configs" "$site.tmp/syntaxes" "$site.tmp/demo" "$site.tmp/bench"
cp "$src"/docs/docs/fonts/Libron-*.woff2 "$src/docs/docs/fonts/OFL.txt" "$site.tmp/fonts/"
for preset in oxford-spires grandtour helipr-ouster newer-college; do
  cp "$home/pelorus-configs/$preset.rl" "$site.tmp/configs/"
done
cp "$home/ratslang/vscode/syntaxes/rl.tmLanguage.json" "$site.tmp/syntaxes/ratslang.tmLanguage.json"
# Upstream CI uploads the benchmark panel to bench/ on its own server. Empty stubs keep the console clean.
: > "$site.tmp/bench/bench.css"
: > "$site.tmp/bench/bench.js"
cp "$src/web/demo/README.md" "$site.tmp/demo/"
rm -rf "$site" && mv "$site.tmp" "$site"
echo "Built $site"
