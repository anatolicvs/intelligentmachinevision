#!/usr/bin/env bash
# Build the environment of the soft-body evaluation stage (upstream real2sim-eval, MIT).
# Result: $R2SE/src (working copy of the pinned submodule), $R2SE/venv (uv, CPython 3.11, torch 2.7.1+cu128).
# Run once on a machine with internet access and a CUDA 12 toolkit; GPU jobs reuse it.
#   bash real2sim2real/softbody_eval/install_env.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
source "$REPO/tools/env.sh" >/dev/null 2>&1 || true
R2SE=${R2SE:-${IMV_DATA:-$HOME/imv_data}/real2sim_eval}
UP=$REPO/third_party/real2sim-eval
# CUDA 12.8 compiler and headers from conda-forge, so the build does not depend on a system toolkit.
# The host compiler stays the system gcc (11 on EL9): a newer gcc would need a newer libstdc++ at run time.
mkdir -p "$R2SE/toolenv"
cat > "$R2SE/toolenv/pixi.toml" <<'TOML'
[workspace]
name = "r2se-toolenv"
channels = ["conda-forge"]
platforms = ["linux-64"]

[dependencies]
cuda-version = "12.8.*"
cuda-nvcc = "12.8.*"
cuda-cudart-dev = "12.8.*"
ninja = "*"
TOML
( cd "$R2SE/toolenv" && pixi install )
TE=$R2SE/toolenv/.pixi/envs/default
export CUDA_HOME=$TE PATH=$TE/bin:$PATH
export CPATH=$TE/targets/x86_64-linux/include${CPATH:+:$CPATH}
# Ampere, Ada and Hopper only: the cluster rule keeps jobs off V100 (sm_70).
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-"8.0;8.6;8.9;9.0"}
mkdir -p "$R2SE"/{src,log,hf_home}

# 1. Working copy of the pinned upstream commit and its policy submodule (the build writes into it).
if [[ ! -f $R2SE/src/.upstream_commit ]]; then
  git -C "$UP" archive --format=tar HEAD | tar -x -C "$R2SE/src"
  git -C "$UP/policy" archive --format=tar --prefix=policy/ HEAD | tar -x -C "$R2SE/src"
  git -C "$UP" rev-parse HEAD > "$R2SE/src/.upstream_commit"
  git -C "$UP/policy" rev-parse HEAD > "$R2SE/src/.policy_commit"
fi
ln -sfn "$R2SE/log" "$R2SE/src/log"

# 2. GLM headers for the rasterizer (upstream asks for libglm-dev; a header-only clone works without root).
if [[ ! -d $R2SE/glm/glm ]]; then
  git clone --depth 1 --branch 1.0.1 https://github.com/g-truc/glm.git "$R2SE/glm"
fi
export CPATH=$R2SE/glm${CPATH:+:$CPATH}

# 3. Python environment.
UV="pixi exec uv"
command -v uv >/dev/null && UV=uv
if [[ ! -x $R2SE/venv/bin/python ]]; then $UV venv --python 3.11 "$R2SE/venv"; fi
PY=$R2SE/venv/bin/python
$UV pip install --python "$PY" torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
$UV pip install --python "$PY" -r "$R2SE/src/pyproject.toml"
$UV pip install --python "$PY" -e "$R2SE/src/policy/third_party/lerobot" -e "$R2SE/src/policy/third_party/openpi" \
  -e "$R2SE/src/policy/third_party/openpi/packages/openpi-client" || \
  $UV pip install --python "$PY" -e "$R2SE/src/policy/third_party/lerobot" -e "$R2SE/src/policy/third_party/openpi"
$UV pip install --python "$PY" -r "$R2SE/src/policy/pyproject.toml" || true
$UV pip install --python "$PY" transforms3d plyfile viser pynput "numpy==1.26.4" "pyarrow==17.0.0" tensorboard pytest
( cd "$R2SE/src/third-party/urdfpy-0.0.22" && $UV pip install --python "$PY" -e . )
( cd "$R2SE/src/third-party/diff-gaussian-rasterization-w-depth" && $UV pip install --python "$PY" --no-build-isolation -e . )
"$PY" -c "import torch, warp, sapien, diff_gaussian_rasterization, lerobot; print('ok torch', torch.__version__, 'warp', warp.__version__)"
"$PY" -m pip freeze > "$R2SE/venv_freeze.txt" 2>/dev/null || $UV pip freeze --python "$PY" > "$R2SE/venv_freeze.txt"
echo "environment ready: $R2SE/venv"
