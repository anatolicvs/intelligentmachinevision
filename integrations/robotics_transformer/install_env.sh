#!/bin/bash
# Create the Python environment of the upstream RT-1 code in third_party/robotics_transformer (ours).
# Upstream: google-research/robotics_transformer at 4569641 (last commit 2023-02-10). CPU only.
# Run one time from the repository root, on a node with internet. Tools: pixi, git, curl, tar, patch, sha256sum.
# Time and size of an install from an empty folder: integrations/robotics_transformer/results/install_fresh.json.
#
#   bash integrations/robotics_transformer/install_env.sh           # install, then check
#   bash integrations/robotics_transformer/install_env.sh check     # only check the venv, the lock and the LFS files
#
# Variables:
#   RT1_HOME               folder for the venv, tensor2robot, caches and run outputs. Default $IMV_DATA/robotics_transformer.
#                          It must be outside every git work tree. The script stops otherwise.
#   UV_CACHE_DIR           default $RT1_HOME/uv_cache
#   UV_PYTHON_INSTALL_DIR  default $RT1_HOME/uv_python. The venv must use a Python from this folder: install makes
#                          the venv again when its Python is elsewhere, and check fails.
#
# Result in $RT1_HOME:
#   venv/                          Python 3.10, TensorFlow 2.11.1, tf-agents 0.15.0: the 64 pins of the lock
#   uv_python/                     the Python 3.10 of the venv (managed by uv)
#   t2r/tensor2robot/              tensor2robot at ed816f4 with our TF2 patch and a generated t2r_pb2.py
#   pkgroot/robotics_transformer   link to the submodule, so "import robotics_transformer" works in every folder
#   downloads/, uv_cache/
#
# Files next to this script:
#   requirements-rt1.in         the direct pins (versions of early 2023, the era of the RT-1 code)
#   requirements-rt1.lock.txt   all 64 pins: uv pip compile --python-version 3.10 --exclude-newer 2023-04-01
#   build-constraints.txt       setuptools and wheel for the gym 0.23.0 sdist
#   patches/tensor2robot-ed816f4-tf2.patch   replaces tensorflow.contrib, which TensorFlow 2 does not have
#
# Fixes. Each step failed without its fix:
#   1. requirements.txt:9 "git+https://github.com/google-research/tensor2robot" fails: tensor2robot has no setup.py
#      and no pyproject.toml. A .pth file puts $RT1_HOME/t2r on sys.path.
#   2. tensor2robot/proto/t2r_pb2.py is not in git. protoc 3.19.6 makes it: TensorFlow 2.11 needs protobuf < 3.20,
#      and the output of a newer protoc does not load with the protobuf 3.19.6 runtime.
#   3. tensor2robot/utils/tensorspec_utils.py:31 imports tensorflow.contrib. The patch uses tf.TensorSpec and
#      tensorflow.python.util.nest.
#   4. numpy 1.24 removed np.bool, which tf-agents 0.15.0 uses. The lock pins numpy 1.23.5.
# GPU: not set up. TensorFlow 2.11 needs CUDA 11.2 and cuDNN 8.1 (https://www.tensorflow.org/install/source#gpu).
# All our runs hide the GPUs with CUDA_VISIBLE_DEVICES="".
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
# shellcheck source=tools/env.sh
source "$REPO/tools/env.sh"
RT1_HOME=${RT1_HOME:-$IMV_DATA/robotics_transformer}
RT1_SRC=$REPO/third_party/robotics_transformer
PY_VERSION=3.10
ERA_CUTOFF=2023-04-01T00:00:00Z
T2R_SHA=ed816f4d753bd05b0d86f671803127e6d6338642
T2R_SPEC_SHA256=81fa359033457131cef9b2b2c403a78850cf7cd98fd9fafa481f4a29916a2ec9   # utils/tensorspec_utils.py
T2R_PROTO_SHA256=d672c2d36cfe671fad5c7fb1230e4cdd75192d2ab217272f6843f7206be84661  # proto/t2r.proto
PROTOC_SPEC=libprotobuf==3.19.6
LOCK=$HERE/requirements-rt1.lock.txt

# Stop when RT1_HOME is inside a git work tree, for example a link into the submodule.
probe=$RT1_HOME
while [[ ! -e $probe ]]; do probe=$(dirname "$probe"); done
if top=$(git -C "$probe" rev-parse --show-toplevel 2>/dev/null); then
  echo "[rt1_env] RT1_HOME=$RT1_HOME is inside the git work tree $top." >&2
  echo "[rt1_env] Set RT1_HOME to a folder outside git, for example RT1_HOME=\$IMV_DATA/robotics_transformer_env." >&2
  exit 1
fi
[[ -d $RT1_SRC/tokenizers ]] || { echo "[rt1_env] $RT1_SRC is empty: git submodule update --init third_party/robotics_transformer" >&2; exit 2; }

export UV_LINK_MODE=copy
export UV_CACHE_DIR=${UV_CACHE_DIR:-$RT1_HOME/uv_cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$RT1_HOME/uv_python}
PY=$RT1_HOME/venv/bin/python
uv() { pixi exec uv "$@"; }
venv_home() { sed -n 's/^home = //p' "$RT1_HOME/venv/pyvenv.cfg" 2>/dev/null; }
# True when the venv exists and its Python comes from UV_PYTHON_INSTALL_DIR (links resolved).
venv_python_inside() {
  local home
  home=$(venv_home)
  [[ -x $PY && -n $home && $(realpath -m "$home") == "$(realpath -m "$UV_PYTHON_INSTALL_DIR")"/* ]]
}
# CPU only, quiet TensorFlow, and all .pyc files outside the submodule.
py() { CUDA_VISIBLE_DEVICES="" PYTHONPYCACHEPREFIX="$RT1_HOME/pycache" TF_CPP_MIN_LOG_LEVEL=2 "$PY" "$@"; }

install_env() {
  mkdir -p "$RT1_HOME/downloads" "$RT1_HOME/pkgroot" "$RT1_HOME/t2r"
  if ! venv_python_inside; then
    if [[ -x $PY ]]; then echo "[rt1_env] the venv uses the Python in $(venv_home), outside UV_PYTHON_INSTALL_DIR: new venv"; fi
    uv venv --clear --managed-python --python "$PY_VERSION" "$RT1_HOME/venv"
  fi
  uv pip sync --python "$PY" --exclude-newer "$ERA_CUTOFF" --build-constraints "$HERE/build-constraints.txt" "$LOCK"

  local t2r=$RT1_HOME/t2r/tensor2robot archive=$RT1_HOME/downloads/tensor2robot-$T2R_SHA.tar.gz
  if [[ ! -d $t2r ]]; then
    [[ -f $archive ]] || curl -fsSL -o "$archive" "https://github.com/google-research/tensor2robot/archive/$T2R_SHA.tar.gz"
    tar -xzf "$archive" -C "$RT1_HOME/t2r"
    mv "$RT1_HOME/t2r/tensor2robot-$T2R_SHA" "$t2r"
    echo "$T2R_PROTO_SHA256  $t2r/proto/t2r.proto" | sha256sum -c -
  fi
  if grep -q "from tensorflow.contrib import framework" "$t2r/utils/tensorspec_utils.py"; then
    echo "$T2R_SPEC_SHA256  $t2r/utils/tensorspec_utils.py" | sha256sum -c -
    patch -p1 -d "$t2r" < "$HERE/patches/tensor2robot-ed816f4-tf2.patch"
  fi
  if [[ ! -f $t2r/proto/t2r_pb2.py ]]; then
    (cd "$RT1_HOME/t2r" && pixi exec --spec "$PROTOC_SPEC" protoc --proto_path=. --python_out=. tensor2robot/proto/t2r.proto)
  fi
  ln -sfn "$RT1_SRC" "$RT1_HOME/pkgroot/robotics_transformer"
  local site
  site=$(py -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  printf '%s\n' "$RT1_HOME/t2r" "$RT1_HOME/pkgroot" > "$site/rt1_paths.pth"

  # Smoke test from a folder outside the repository: the stack, tensor2robot and the upstream package import.
  (cd "$RT1_HOME" && py - <<'PY'
from importlib.metadata import version
import platform
import tensorflow as tf
import robotics_transformer
from robotics_transformer import sequence_agent, transformer_network  # noqa: F401
from tensor2robot.utils import tensorspec_utils  # noqa: F401
names = ("tf-agents", "tensorflow-probability", "gin-config", "tensorflow-hub", "numpy", "protobuf")
print("[rt1_env] python", platform.python_version(), "| tensorflow", tf.__version__,
      "|", " | ".join(f"{n} {version(n)}" for n in names))
print("[rt1_env] import robotics_transformer: ok")
PY
  )
}

check_env() {
  if ! venv_python_inside; then
    echo "[rt1_env] the venv is missing, or its Python ($(venv_home)) is outside UV_PYTHON_INSTALL_DIR." >&2
    echo "[rt1_env] Run: bash integrations/robotics_transformer/install_env.sh" >&2
    return 1
  fi
  echo "[rt1_env] the venv uses the Python of UV_PYTHON_INSTALL_DIR"
  uv pip check --python "$PY"
  if diff <(uv pip freeze --python "$PY" | sort) <(grep '==' "$LOCK" | sort); then
    echo "[rt1_env] the venv holds exactly the $(grep -c '==' "$LOCK") pins of the lock"
  else
    echo "[rt1_env] the venv differs from the lock (lines above)" >&2
    return 1
  fi
  local f files
  shopt -s nullglob
  files=("$RT1_SRC"/trained_checkpoints/*/variables/variables.data-* "$RT1_SRC"/trained_checkpoints/*/ckpt-*.data-*)
  shopt -u nullglob
  if ((${#files[@]} != 6)); then
    echo "[rt1_env] found ${#files[@]} checkpoint data files, expected 6 (3 SavedModels, 3 training checkpoints)." >&2
    echo "[rt1_env] Run: git -C third_party/robotics_transformer lfs pull" >&2
    return 1
  fi
  for f in "${files[@]}"; do
    if head -c 200 "$f" | grep -q "git-lfs.github.com/spec"; then
      echo "[rt1_env] ${f#"$REPO"/} is a Git LFS pointer. Run: git -C third_party/robotics_transformer lfs pull" >&2
      return 1
    fi
  done
  echo "[rt1_env] the ${#files[@]} checkpoint data files are real files, not Git LFS pointers"
}

case ${1:-install} in
  install) install_env; check_env ;;
  check) check_env ;;
  *) echo "usage: install_env.sh [install|check]" >&2; exit 2 ;;
esac
