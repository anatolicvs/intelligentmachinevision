#!/usr/bin/env bash
# Builds projectairsim-runtime (the simulator without Unreal) and the Python environment of this lesson.
#
#   bash integrations/project_airsim/build_upstream.sh
#
# What it does:
#   1. Makes a tool environment outside the repository: $IMV_DATA/project_airsim/toolenv
#      (clang 18, libc++, lld, CMake, Ninja; all from conda-forge). No system package is needed.
#   2. Copies the submodule to $IMV_DATA/project_airsim/src, because the build writes into its source tree.
#   3. Builds the runtime in Release mode: $IMV_DATA/project_airsim/build.
#   4. Makes $IMV_DATA/project_airsim/venv with the upstream Python client, NumPy, Matplotlib and pytest.
# The first build takes about 12 minutes with 24 jobs. More than half of it is OpenSSL.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
P=$IMV_DATA/project_airsim
UPSTREAM=$REPO/third_party/ProjectAirSim
JOBS=${JOBS:-24}

if [[ ! -f "$UPSTREAM/CMakeLists.txt" ]]; then
  echo "third_party/ProjectAirSim is missing. Run: git submodule update --init third_party/ProjectAirSim" >&2
  exit 1
fi

mkdir -p "$P/toolenv" "$P/cache/tmp" "$P/src"
export PIXI_CACHE_DIR=$P/cache/pixi RATTLER_CACHE_DIR=$P/cache/pixi UV_CACHE_DIR=$P/cache/uv TMPDIR=$P/cache/tmp
cat > "$P/toolenv/pixi.toml" <<'TOML'
[workspace]
name = "project-airsim-toolenv"
channels = ["conda-forge"]
platforms = ["linux-64"]

[dependencies]
clangxx = "18.*"
libcxx = "18.*"
libcxx-devel = "18.*"
llvm-openmp = "18.*"
lld = "18.*"
cmake = "3.31.*"
ninja = "*"
make = "*"
perl = "*"
git = "*"
gcc_impl_linux-64 = "11.*"
sysroot_linux-64 = "2.28.*"
uv = "*"
TOML
(cd "$P/toolenv" && pixi install)

rsync -a --delete --exclude .git --exclude unity --exclude docs/images "$UPSTREAM/" "$P/src/"
# Upstream names clang-13. With clang 13 the JSBSim library does not link here, clang 18 works.
sed -i 's/set(CMAKE_C_COMPILER clang-13)/set(CMAKE_C_COMPILER clang)/; s/set(CMAKE_CXX_COMPILER clang++-13)/set(CMAKE_CXX_COMPILER clang++)/' "$P/src/CMakeLists.txt"

(
  E=$P/toolenv/.pixi/envs/default
  S=$E/x86_64-conda-linux-gnu/sysroot
  unset UE_ROOT
  export PATH=$E/bin:/usr/bin:/bin HOME=$P/cache CCACHE_DISABLE=1 LIBRARY_PATH=$E/lib
  export CFLAGS="--sysroot=$S" CXXFLAGS="--sysroot=$S"
  export LDFLAGS="--sysroot=$S -fuse-ld=lld -L$E/lib -Wl,-rpath,$E/lib"
  # Red Hat systems install to lib64, the upstream copy step reads lib.
  for d in nng-install openssl-install; do
    mkdir -p "$P/build/_deps/$d/lib"
    ln -sfn lib "$P/build/_deps/$d/lib64"
  done
  cmake -G Ninja -S "$P/src" -B "$P/build" -DCMAKE_BUILD_TYPE=Release \
    -DPROJECTAIRSIM_ENABLE_ONNX_RUNTIME=FALSE -DPROJECTAIRSIM_BUILD_UNITY=OFF
  cmake --build "$P/build" --target projectairsim-runtime -j "$JOBS"
)

UV=$P/toolenv/.pixi/envs/default/bin/uv
if [[ ! -x "$P/venv/bin/python" ]]; then
  "$UV" venv --python 3.12 "$P/venv"
fi
"$UV" pip install --python "$P/venv/bin/python" "$UPSTREAM/client/python/projectairsim" numpy scipy matplotlib pytest
"$P/build/samples/projectairsim_runtime/projectairsim-runtime" --help | head -3
echo "ready: $P"
