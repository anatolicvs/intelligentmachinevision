#!/usr/bin/env bash
# Install PyCuVSLAM 17.0.1 in a container. The wheel needs glibc 2.39 (manylinux_2_39); the container has Debian 13.
# Usage: export IMV_DATA=${IMV_DATA:-$HOME/imv_data}&& bash integrations/cuvslam/setup.sh
# Result: $IMV_DATA/cuvslam/{python.sif, venv/, wheels/}. Run Python with integrations/cuvslam/py.sh.
set -euo pipefail
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=$IMV_DATA/cuvslam
VERSION=17.0.1
WHEEL=cuvslam-${VERSION}+cu12-cp312-abi3-manylinux_2_39_x86_64.whl
SHA256=a02e41dae6e2b6547a0cad81ff59743e5224a8f23d0c4fd42fac095e4a37ac2b  # GitHub release digest of the wheel
mkdir -p "$ROOT/wheels" "$ROOT/pip_cache"
export SINGULARITY_CACHEDIR=$IMV_DATA/containers/cache SINGULARITY_TMPDIR=$IMV_DATA/containers/tmp
[[ -f $ROOT/python.sif ]] || singularity pull "$ROOT/python.sif" docker://python:3.12-slim-trixie
if [[ ! -f $ROOT/wheels/$WHEEL ]]; then
  curl -fL -o "$ROOT/wheels/$WHEEL.part" \
    "https://github.com/nvidia-isaac/cuVSLAM/releases/download/v${VERSION}/${WHEEL/+/%2B}"
  mv "$ROOT/wheels/$WHEEL.part" "$ROOT/wheels/$WHEEL"
fi
echo "$SHA256  $ROOT/wheels/$WHEEL" | sha256sum -c -
run() { singularity exec --cleanenv --env PIP_CACHE_DIR="$ROOT/pip_cache" -B "$IMV_DATA" "$ROOT/python.sif" "$@"; }
[[ -x $ROOT/venv/bin/python ]] || run python3 -m venv "$ROOT/venv"
run "$ROOT/venv/bin/pip" install --quiet --upgrade pip
# The 17.0.1 wheel links cuBLAS 12, cuSOLVER 11 and cuSPARSE 12 but does not ship them: take them from PyPI (CUDA 12.6,
# the CUDA version of the bundled runtime). py.sh puts their lib folders on LD_LIBRARY_PATH. numpy and pillow read the frames.
run "$ROOT/venv/bin/pip" install --quiet "$ROOT/wheels/$WHEEL" numpy==2.3.5 pillow==12.0.0 \
  nvidia-cublas-cu12==12.6.4.1 nvidia-cusolver-cu12==11.7.1.2 nvidia-cusparse-cu12==12.5.4.2 nvidia-nvjitlink-cu12==12.6.85
run "$ROOT/venv/bin/pip" freeze > "$ROOT/requirements.lock.txt"
bash "$(dirname "$0")/py.sh" -c "import cuvslam; print('cuvslam', cuvslam.__version__ if hasattr(cuvslam, '__version__') else 'ok')"
