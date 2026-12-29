#!/usr/bin/env bash
# Build the environment of the mlsysbook lesson: a copy of TinyTorch and MLSys·im from the pinned submodule,
# and one uv environment with both packages, PyTorch (CUDA 12.8 wheels) and the test tools.
#
# Usage, from the repository root:
#   bash integrations/mlsysbook/install_env.sh
#
# Result (all under $IMV_DATA/mlsysbook, default ~/imv_data/mlsysbook):
#   src/tinytorch, src/mlsysim   `git archive` copies of the submodule folders (the submodule stays clean)
#   src/COMMIT                   the submodule commit of the copies
#   venv/                        Python 3.12 environment
#   uv_cache/                    uv download cache (safe to delete)
#   venv_freeze.txt              the exact package versions
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${MLSYSBOOK_ROOT:-$IMV_DATA/mlsysbook}
SUB=$REPO/third_party/cs249r_book
export UV_CACHE_DIR=$ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python
export PYTHONNOUSERSITE=1
mkdir -p "$ROOT/src"

COMMIT=$(git -C "$SUB" rev-parse HEAD)
if [[ ! -f $ROOT/src/COMMIT || $(cat "$ROOT/src/COMMIT") != "$COMMIT" ]]; then
  echo "[install] copy tinytorch/ and mlsysim/ of $COMMIT"
  rm -rf "$ROOT/src/tinytorch" "$ROOT/src/mlsysim" "$ROOT/src/books" "$ROOT/src/slides" "$ROOT/src/binder"
  git -C "$SUB" archive --format=tar "$COMMIT" tinytorch mlsysim | tar -x -C "$ROOT/src"
  # The MLSys·im tests also read data series, concept maps and audit receipts of the book repository (about 85 MB):
  # books/*/*/data, books/datapackage.json, the *_concepts.yml maps, slides/*/images/data and binder/.
  mapfile -t EXTRA < <(git -C "$SUB" ls-files 'books/*/*/data/*' 'slides/*/images/data/*' 'books/*/*/*_concepts.yml' \
    | sed -E 's#(/data)/.*#\1#' | sort -u)
  git -C "$SUB" archive --format=tar "$COMMIT" -- "${EXTRA[@]}" books/datapackage.json books/DATA_PROVENANCE.md binder \
    | tar -x -C "$ROOT/src"
  echo "$COMMIT" > "$ROOT/src/COMMIT"
fi

if [[ ! -x $ROOT/venv/bin/python ]]; then
  pixi exec uv venv --python 3.12 "$ROOT/venv"
fi
PY=$ROOT/venv/bin/python
# TinyTorch: its requirements.txt (tests, nbdev export) and the package itself, editable, because
# `tito dev export --all` writes the package files into src/tinytorch/tinytorch/.
pixi exec uv pip install --python "$PY" -r "$ROOT/src/tinytorch/requirements.txt"
pixi exec uv pip install --python "$PY" -e "$ROOT/src/tinytorch"
# MLSys·im: the analytical model of the book (Apache-2.0).
pixi exec uv pip install --python "$PY" "$ROOT/src/mlsysim"
# Measurements on the GPU and the lesson tests.
pixi exec uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1"
# pip: the TinyTorch environment test asks for a package installer; matplotlib: the MLSys·im figure tests.
pixi exec uv pip install --python "$PY" "scipy>=1.14" "tensorboard>=2.18" "pytest-xdist>=3.6" pip "matplotlib>=3.10"
pixi exec uv pip freeze --python "$PY" > "$ROOT/venv_freeze.txt"

# Text for the quantization experiment: tiny Shakespeare (public domain), the file that TinyTorch's
# milestones/data_manager.py names. The SHA-256 goes into data/MANIFEST.txt.
mkdir -p "$ROOT/data"
if [[ ! -f $ROOT/data/tinyshakespeare.txt ]]; then
  curl -fsSL -o "$ROOT/data/tinyshakespeare.txt" \
    https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
  sha256sum "$ROOT/data/tinyshakespeare.txt" | sed "s#$ROOT/##" > "$ROOT/data/MANIFEST.txt"
fi
echo "[install] done: $PY"
"$PY" -c "import tinytorch, mlsysim, torch; print('tinytorch', tinytorch.__file__); print('mlsysim', mlsysim.__version__); print('torch', torch.__version__)"
