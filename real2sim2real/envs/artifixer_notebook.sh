#!/usr/bin/env bash
# Add packages for work in a notebook to the ArtiFixer container. Run once, with internet, after
# envs/artifixer.sh. The container image stays as it is: the packages go to two folders that the job puts on PYTHONPATH.
#
#   bash real2sim2real/envs/artifixer_notebook.sh
#
# Result, under $R2S_ROOT/envs (default $IMV_DATA/real2sim2real/envs):
#   artifixer_notebook/   viser (web viewer), MuJoCo, pycolmap
#   playground_py312/     what the 3DGRUT ray-tracing playground needs: Kaolin (built here), Warp, USD
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
PY=$ROOT/envs/artifixer/bin/python
NOTEBOOK=$ROOT/envs/artifixer_notebook
PLAY=$ROOT/envs/playground_py312
BUILD=$ROOT/tools/kaolin_build
KAOLIN=c2da967b9e0d8e3ebdbd65d3e8464d7e39005203
mkdir -p "$NOTEBOOK" "$PLAY" "$BUILD"

# Headers that the two 3DGRUT renderers compile against.
git -C "$REPO/third_party/3DGRUT-ArtiFixer" submodule update --init --recursive thirdparty/tiny-cuda-nn threedgrt_tracer/dependencies/optix-dev

pip_into() { "$PY" -m pip install --no-cache-dir --no-deps --upgrade --target "$@"; }
# mujoco and mujoco-core share one folder, so they go into the same call.
pip_into "$NOTEBOOK" viser==1.1.1 msgspec==0.19.0 websockets==15.0.1 zstandard==0.25.0 mujoco==4.0.1 mujoco-core==4.0.1 \
  pycolmap==3.12.6 plyfile==1.1.5 glfw==2.11.1 pyopengl==4.0.0 etils==1.15.0 importlib_resources==7.1.0 zipp==4.1.2 \
  shapely==2.2.0 mapbox_earcut==2.1.0
pip_into "$PLAY" warp-lang==1.20.1 usd-core==26.11 pygltflib==1.16.5 dataclasses-json==0.6.7 marshmallow==4.4.0 \
  typing-inspect==0.9.0 mypy-extensions==1.2.0 ipycanvas==0.14.3 ipyevents==2.0.4 jupyter-client==8.10.0 comm==0.2.3 libigl==2.6.3

if [[ ! -d $PLAY/kaolin ]]; then
  [[ -d $BUILD/kaolin ]] || git clone https://github.com/NVIDIAGameWorks/kaolin "$BUILD/kaolin"
  git -C "$BUILD/kaolin" checkout --quiet "$KAOLIN"
  git -C "$BUILD/kaolin" submodule update --init --recursive
  # PyTorch 2.11 needs a scalar type in this macro.
  sed -i 's/AT_DISPATCH_FLOATING_TYPES_AND_HALF(feats_in.type()/AT_DISPATCH_FLOATING_TYPES_AND_HALF(feats_in.scalar_type()/' \
    "$BUILD/kaolin/kaolin/csrc/render/spc/raytrace_cuda.cu"
  (cd "$BUILD/kaolin" && SINGULARITYENV_IGNORE_TORCH_VER=1 SINGULARITYENV_FORCE_CUDA=1 SINGULARITYENV_MAX_JOBS=8 SINGULARITYENV_TORCH_CUDA_ARCH_LIST="7.0;8.0;9.0" SINGULARITYENV_CUDA_HOME=/usr/local/cuda \
    "$PY" -m pip install --no-build-isolation --no-deps --target "$PLAY" .)
fi
PYTHONPATH=$PLAY:$NOTEBOOK "$PY" -c "import kaolin, mujoco, pycolmap, viser; print('[artifixer_notebook.sh] viser', viser.__version__, 'mujoco', mujoco.__version__, 'kaolin', kaolin.__version__)"
