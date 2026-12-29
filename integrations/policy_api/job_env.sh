# Shared settings of the policy API jobs (ours). The slurms/policy_api_*.sh scripts source
# this file. It defines `pyrun`, which runs Python with the project's packages, and the data folders.
#
# Settings (each has a default):
#   POLICY_API_ROOT  data folder: videos, frames, models, runs. Default $IMV_DATA/policy_api.
#   RUNTIME          container (default): vLLM release image + overlay; venv: the uv environment of install_env.sh,
#                    run through "uv run" (pixi provides uv).
#   VLLM_TAG         tag of docker://vllm/vllm-openai. Default v0.35.0-x86_64.
#   VLLM_IMAGE       image file. Default $IMV_DATA/containers/vllm-openai-$VLLM_TAG.sif (slurms/policy_api_image.sh).
#   OMP_THREADS      CPU threads of each Python process. Default 8 (vLLM drops workers to 1 thread if unset).
ROOT=${POLICY_API_ROOT:-$IMV_DATA/policy_api}
RUNTIME=${RUNTIME:-container}
VLLM_TAG=${VLLM_TAG:-v0.35.0-x86_64}
VLLM_IMAGE=${VLLM_IMAGE:-$IMV_DATA/containers/vllm-openai-$VLLM_TAG.sif}
OVERLAY=$ROOT/overlay
OMP_THREADS=${OMP_THREADS:-8}
JOB=${POLICY_API_JOB:-${SLURM_JOB_ID:-manual}}     # POLICY_API_JOB: a name of its own for a step in another job
# Ray keeps sockets in its temp folder; a Unix socket path must stay short, so it lives under /tmp.
RAY_TMP=/tmp/policy_api_ray_$JOB
DATA_REAL=$(readlink -f "$IMV_DATA")
mkdir -p "$ROOT/cache" "$RAY_TMP"
ROOT_REAL=$(readlink -f "$ROOT")    # the container needs its own bind when this folder is outside $IMV_DATA
# Ray 2.61 starts a cluster only with an authentication token. Each job makes its own single-node cluster, so a
# fresh token in a file that only the job owner can read serves every Ray process of the job.
RAY_TOKEN=$RAY_TMP/auth_token
[[ -s $RAY_TOKEN ]] || (umask 077; od -An -N32 -tx1 /dev/urandom | tr -d ' \n' > "$RAY_TOKEN")

# The venv runtime starts every Python process with "uv run" and the interpreter of the uv environment.
# pixi provides uv, as in install_env.sh.
UV_BIN=
if [[ $RUNTIME == venv ]]; then UV_BIN=$(env -u PYTHONPATH pixi exec --spec uv which uv 2>/dev/null) || UV_BIN=; fi

PY_ENV=(PYTHONNOUSERSITE=1 PYTHONPATH="$REPO:$OVERLAY" POLICY_API_ROOT="$ROOT" IMV_DATA="$DATA_REAL"
        HF_HOME="$ROOT/hf_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
        VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 XDG_CACHE_HOME="$ROOT/cache" VLLM_CACHE_ROOT="$ROOT/cache/vllm"
        TRITON_CACHE_DIR="$ROOT/cache/triton" MPLCONFIGDIR="$ROOT/cache/matplotlib" FLASHINFER_WORKSPACE_BASE="$ROOT/cache" RAY_TMPDIR="$RAY_TMP"
        OMP_NUM_THREADS="$OMP_THREADS" MPLBACKEND=Agg RAY_USAGE_STATS_ENABLED=0 RAY_AUTH_TOKEN_PATH="$RAY_TOKEN"
        USE_HUB_KERNELS=0
        RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
        no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost)

# RAY_ENABLE_UV_RUN_RUNTIME_ENV=0: under "uv run", Ray would upload the working folder (the repository) to its
# workers. The workers of a single-node cluster start from the same environment, so they need no upload.
# The job name reaches Python (TensorBoard folders, results files). POLICY_API_MEM_FRACTION caps the PyTorch memory
# of each training process on its GPU (engine.cap_gpu_memory), for a run inside another job that has room.
PY_ENV+=(POLICY_API_JOB="$JOB")
[[ -n ${POLICY_API_MEM_FRACTION:-} ]] && PY_ENV+=(POLICY_API_MEM_FRACTION="$POLICY_API_MEM_FRACTION")
[[ -n ${POLICY_API_FRAME_DIR:-} ]] && PY_ENV+=(POLICY_API_FRAME_DIR="$POLICY_API_FRAME_DIR")

# TensorBoard event files of the training loops (integrations/policy_api/tb.py), when the job sets the root.
if [[ -n ${TENSORBOARD_ROOT:-} ]]; then
  mkdir -p "$TENSORBOARD_ROOT"
  PY_ENV+=(TENSORBOARD_ROOT="$(readlink -f "$TENSORBOARD_ROOT")")
fi

pyrun() {  # pyrun ARGS...: python3 ARGS with the project's packages; CUDA_VISIBLE_DEVICES passes through
  local cvd=()
  [[ -n ${CUDA_VISIBLE_DEVICES:-} ]] && cvd=(CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES")
  if [[ $RUNTIME == container ]]; then
    local envs=() kv
    for kv in "${PY_ENV[@]}" "${cvd[@]}"; do envs+=(--env "$kv"); done
    singularity exec --nv --cleanenv --bind "$DATA_REAL" --bind "$ROOT_REAL" --bind "$REPO" --bind /tmp "${envs[@]}" \
      "$VLLM_IMAGE" python3 "$@"
  else
    env -u PYTHONPATH "${PY_ENV[@]}" "${cvd[@]}" PYTHONPATH="$REPO" \
      "$UV_BIN" run --no-project --python "$ROOT/venv/bin/python" python "$@"
  fi
}

shrun() {  # shrun 'COMMANDS': bash commands with the same packages; `python3` is the project's Python
  local cvd=()
  [[ -n ${CUDA_VISIBLE_DEVICES:-} ]] && cvd=(CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES")
  if [[ $RUNTIME == container ]]; then
    local envs=() kv
    for kv in "${PY_ENV[@]}" "${cvd[@]}"; do envs+=(--env "$kv"); done
    singularity exec --nv --cleanenv --bind "$DATA_REAL" --bind "$ROOT_REAL" --bind "$REPO" --bind /tmp "${envs[@]}" \
      "$VLLM_IMAGE" bash -c "$1"
  else
    env -u PYTHONPATH "${PY_ENV[@]}" "${cvd[@]}" PYTHONPATH="$REPO" \
      "$UV_BIN" run --no-project --python "$ROOT/venv/bin/python" bash -c "$1"
  fi
}

check_runtime() {
  if [[ $RUNTIME == container ]]; then
    [[ -f $VLLM_IMAGE ]] || { echo "missing $VLLM_IMAGE: run slurms/policy_api_image.sh" >&2; return 1; }
    [[ -d $OVERLAY ]] || { echo "missing $OVERLAY: run slurms/policy_api_image.sh" >&2; return 1; }
  else
    [[ -x $ROOT/venv/bin/python ]] || { echo "missing $ROOT/venv: run install_env.sh" >&2; return 1; }
    [[ -x $UV_BIN ]] || { echo "no uv: \"pixi exec uv\" must work on this node" >&2; return 1; }
  fi
}
