# Paths and variables of the Cosmos 3 integration (ours). Source this file, do not run it:
#
#   source integrations/cosmos3/env.sh
#
# It first sources tools/env.sh, which loads your site settings (pixi, IMV_DATA). Template: tools/site.example.sh.
# Every large item is below $COSMOS_ROOT (default $IMV_DATA/cosmos, the data directory). Nothing is written into the
# submodule third_party/cosmos-framework: the environment, the caches, the byte code and all outputs
# have their own directory.
#
#   $COSMOS_ROOT/venv        Python 3.13 environment of cosmos-framework (uv sync, see install_env.sh)
#   $COSMOS_ROOT/uv_cache    uv download cache
#   $COSMOS_ROOT/uv_python   Python that uv manages
#   $COSMOS_ROOT/hf_home     Hugging Face cache (checkpoints and datasets)
#   $COSMOS_ROOT/pycache     byte code of the submodule (PYTHONPYCACHEPREFIX)
#   $COSMOS_ROOT/src         copy of the tracked files of the submodule, for the upstream tests
#   $COSMOS_ROOT/outputs     outputs of inference, of the policy server and of training
#   $COSMOS_ROOT/data        datasets (LIBERO in LeRobot format)
#   $COSMOS_ROOT/ffmpeg7/lib FFmpeg 7.1.5 shared libraries for torchcodec (the nodes have no FFmpeg)
#   $COSMOS_ROOT/hf_cli_env  small environment with the `hf` command, which the framework calls for each download
#
# UV_PROJECT_ENVIRONMENT is not set here on purpose. The framework runs `uv run` for a second, small project
# (cosmos_framework/utils/checkpoint_db.py:140-178). With that variable set, uv would replace the packages of
# $COSMOS_VENV by the packages of that small project. install_env.sh sets the variable for its one command only.

_COSMOS3_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/env.sh
source "$_COSMOS3_HERE/../../tools/env.sh"
export COSMOS3_INTEGRATION=$_COSMOS3_HERE
export COSMOS_REPO=${COSMOS_REPO:-$(cd "$_COSMOS3_HERE/../../third_party/cosmos-framework" && pwd)}
export COSMOS_ROOT=${COSMOS_ROOT:-$IMV_DATA/cosmos}
export COSMOS_VENV=$COSMOS_ROOT/venv
export COSMOS_PY=$COSMOS_VENV/bin/python
export COSMOS_UV_VERSION=0.11.29      # tool.uv.required-version in third_party/cosmos-framework/pyproject.toml:354
export COSMOS_CUDA_GROUP=${COSMOS_CUDA_GROUP:-cu130-train}

export UV_CACHE_DIR=$COSMOS_ROOT/uv_cache
export UV_PYTHON_INSTALL_DIR=$COSMOS_ROOT/uv_python
export UV_PYTHON_PREFERENCE=only-managed
export GIT_LFS_SKIP_SMUDGE=1          # the git dependencies (lerobot, Megatron-LM) need no LFS files

export HF_HOME=$COSMOS_ROOT/hf_home
export HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME=$COSMOS_ROOT/cache/xdg
export TORCH_HOME=$COSMOS_ROOT/cache/torch
export PYTHONPYCACHEPREFIX=$COSMOS_ROOT/pycache
export IMAGINAIRE_OUTPUT_ROOT=${IMAGINAIRE_OUTPUT_ROOT:-$COSMOS_ROOT/outputs/train}
export WANDB_MODE=disabled            # no run data leaves the cluster
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}   # docs/inference.md:401

# torchcodec needs FFmpeg shared libraries (docs/setup.md:307). The nodes have none and we have no sudo.
# This directory holds FFmpeg libraries only (vla/tools/openpi_fetch_ffmpeg.py), so it shadows no other library.
export COSMOS_FFMPEG_LIB=${COSMOS_FFMPEG_LIB:-$COSMOS_ROOT/ffmpeg7/lib}
case ":${LD_LIBRARY_PATH:-}:" in
    *":$COSMOS_FFMPEG_LIB:"*) ;;
    *) export LD_LIBRARY_PATH=$COSMOS_FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ;;
esac

# The framework starts `uv run ... hf download` for each checkpoint (checkpoint_db.py:155-167). It needs `uv` on
# PATH: docs/setup.md:176 activates the environment for that. We add its bin directory to PATH, which is the same.
# IMAGINAIRE_HF_CLI_ENVIRONMENT: reuse one environment for the `hf` command (checkpoint_db.py:148-152). Without it
# uv builds a new environment for each download, and that needs the network inside a job.
if [[ -x $COSMOS_VENV/bin/python && ":$PATH:" != *":$COSMOS_VENV/bin:"* ]]; then
    export PATH=$COSMOS_VENV/bin:$PATH
fi
export IMAGINAIRE_HF_CLI_ENVIRONMENT=$COSMOS_ROOT/hf_cli_env

cosmos_uv() {   # uv in the exact version that the lock file needs
    pixi exec --spec "uv==$COSMOS_UV_VERSION" uv "$@"
}
