#!/usr/bin/env bash
# Run urdf2vla GR00T N1.7 commands (convert_dataset, train_vla, release_check, ZMQ server)
# inside Singularity on a Maxwell GPU node. Replaces `docker exec urdf2vla-gr00t`.
#
# Examples (from repository root):
#   vla/singularity/run_gr00t.sh -m urdf2vla.gr00t.entry convert_dataset --project projects/franka --dataset demos
#   vla/singularity/run_gr00t.sh -m urdf2vla.gr00t.entry train_vla --project projects/franka --dataset demos
#   vla/singularity/run_gr00t.sh -m urdf2vla.gr00t.server --model-path ... --port 5556
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
URDF2VLA_DIR="$REPO_ROOT/third_party/urdf2vla"
SIF="${VLA_GROOT_SIF:-/data/dust/user/oezkanay/containers/urdf2vla_gr00t.sif}"
CACHE_ROOT="${VLA_GROOT_CACHE_ROOT:-/data/dust/user/oezkanay/.cache/urdf2vla_gr00t}"
HF_CACHE="${HF_HOME:-/data/dust/user/oezkanay/.cache/huggingface}"

[[ -f "$SIF" ]] || {
    echo "[vla/run_gr00t] Missing Singularity image: $SIF" >&2
    echo "[vla/run_gr00t] Build it first: sbatch --export=ALL,TARGET=groot slurms/vla_build_sif.sh" >&2
    exit 2
}

mkdir -p "$CACHE_ROOT/home" "$CACHE_ROOT/tmp" "$HF_CACHE"

exec singularity exec --nv --cleanenv \
    --bind "$REPO_ROOT:/workspace:rw" \
    --bind "/data/dust/user/oezkanay:/data/dust/user/oezkanay:rw" \
    --bind "$HF_CACHE:/hf_cache:rw" \
    --bind "$CACHE_ROOT:/tmp/vla_gr00t_cache:rw" \
    --pwd "$REPO_ROOT" \
    --env "HOME=/tmp/vla_gr00t_cache/home" \
    --env "HF_HOME=/hf_cache" \
    --env "HUGGINGFACE_HUB_CACHE=/hf_cache/hub" \
    --env "HDF5_USE_FILE_LOCKING=FALSE" \
    --env "TOKENIZERS_PARALLELISM=false" \
    --env "PYTHONDONTWRITEBYTECODE=1" \
    --env "URDF2VLA_GR00T_ROOT=/opt/gr00t" \
    --env "GR00T_ROOT=/opt/gr00t" \
    --env "URDF2VLA_RUNTIME=$SCRIPT_DIR/runtime_maxwell.yaml" \
    --env "PYTHONPATH=$URDF2VLA_DIR/src:/opt/gr00t:$REPO_ROOT:$REPO_ROOT/vla" \
    "$SIF" bash -c 'exec "${GR00T_PYTHON:-python3}" "$@"' -- "$@"
