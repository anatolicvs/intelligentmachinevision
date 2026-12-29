#!/usr/bin/env bash
# Serve NVIDIA Nemotron Nano 9B v2 as a mean-pooling embedding model with vLLM 0.35.0 (ours).
#
#   CUDA_VISIBLE_DEVICES=0 bash integrations/rerun_web/live/serve_embed.sh [PORT] [extra vllm serve options]
#
# Flags (vLLM 0.35.0, docs/models/pooling_models/README.md and vllm/config/pooler.py):
#   --runner pooling --convert embed   NemotronHForCausalLM is a generative class; `embed` wraps it with a pooler
#                                      (vllm/model_executor/models/adapters.py, as_embedding_model).
#   pooling_type MEAN                  the lesson's vector: the mean of the last hidden states over all tokens
#                                      (vla/nemotron_vla/encoders.py, nemotron_embedding). The default is LAST.
#   use_activation false               no L2 normalization: the lesson's vectors are not normalized.
#   --dtype bfloat16                   the lesson loads the model in bfloat16 too.
#   --max-model-len 512                instructions are short; this keeps the KV and Mamba state small.
# With MEAN pooling vLLM turns off chunked prefill and prefix caching for this model (vllm/config/model.py:
# is_chunked_prefill_supported, is_prefix_caching_supported): a mean needs every token of the prompt in one pass.
# The server binds 127.0.0.1 only. The weights are the pinned local copy of the lesson (fetch.py).
set -euo pipefail
port=${1:-8100}
shift || true
data=${IMV_DATA:-$HOME/imv_data}
model=${NEMOTRON_DIR:-$data/nemotron_vla/models/nemotron/6533e8de2c68e4536bf7c411d7a3ce5734111476}
venv=${VLLM_VENV:-$data/rerun_web/vllm_venv}
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
exec env -u PYTHONPATH PYTHONNOUSERSITE=1 "$venv/bin/vllm" serve "$model" \
  --served-model-name nemotron-nano-9b-v2-mean \
  --runner pooling --convert embed \
  --pooler-config '{"pooling_type": "MEAN", "use_activation": false}' \
  --dtype bfloat16 --max-model-len 512 \
  --host 127.0.0.1 --port "$port" \
  --disable-uvicorn-access-log "$@"
