#!/usr/bin/env bash
# Builds the environment of the GDPO GSM8K reproduction outside the repository and downloads the model and the data.
# Run it one time on a machine with internet, from the repository root:
#
#   bash reinforcement_learning/gdpo/install_gsm8k_env.sh
#
# What it writes, all under $GDPO_ROOT (default $IMV_DATA/gdpo):
#   src/        `git archive` of third_party/GDPO at the pinned commit (the clone stays clean)
#   venv/       uv environment from reinforcement_learning/gdpo/env/uv.lock: CPython 3.11, torch 2.6.0,
#               vllm 0.8.5.post1, transformers 4.52.3, deepspeed 0.16.8, flash-attn 2.7.4.post1;
#               then trl 0.18.0-gdpo and open-r1 from src/ with --no-deps
#   hf_home/    Hugging Face cache: Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0) and openai/gsm8k (MIT)
#   uv_python/  the managed CPython of uv
#   venv_freeze.txt, pins.json
#
# The script accepts no license on your behalf. It stops if a Hugging Face repository is gated.
set -uo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
UPSTREAM_COMMIT=4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115
MODEL_SHA=989aa7980e4cf806f80c7fef2b1adb7bc71aa306      # Qwen/Qwen2.5-1.5B-Instruct, branch main on 2026-12-08
GDPO_ROOT=${GDPO_ROOT:-$IMV_DATA/gdpo}
SRC=$GDPO_ROOT/src
VENV=$GDPO_ROOT/venv
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$GDPO_ROOT/uv_python
export HF_HOME=$GDPO_ROOT/hf_home
export PYTHONNOUSERSITE=1
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)
mkdir -p "$GDPO_ROOT/logs" || exit 1

step() { echo "[install] $(date +%H:%M:%S) $*"; }

step "1/5 upstream source $UPSTREAM_COMMIT -> $SRC"
git -C third_party/GDPO cat-file -e "$UPSTREAM_COMMIT^{commit}" 2>/dev/null \
    || { echo "[install] third_party/GDPO does not hold commit $UPSTREAM_COMMIT" >&2; exit 2; }
if [[ "$(cat "$SRC/.commit" 2>/dev/null)" != "$UPSTREAM_COMMIT" ]]; then
    rm -rf "$SRC.part" && mkdir -p "$SRC.part" || exit 1
    git -C third_party/GDPO archive "$UPSTREAM_COMMIT" | tar -x -C "$SRC.part" || exit 1
    rm -rf "$SRC" && mv "$SRC.part" "$SRC" && echo "$UPSTREAM_COMMIT" >"$SRC/.commit" || exit 1
fi

step "2/5 locked environment -> $VENV"
UV_PROJECT_ENVIRONMENT=$VENV "${UV[@]}" sync --frozen --managed-python --python 3.11 \
    --project reinforcement_learning/gdpo/env >"$GDPO_ROOT/logs/install_venv.log" 2>&1 \
    || { tail -20 "$GDPO_ROOT/logs/install_venv.log" >&2; exit 1; }
PY=$VENV/bin/python

step "3/5 trl 0.18.0-gdpo and open-r1 from the upstream source, without their dependency lists"
"${UV[@]}" pip install --python "$PY" --no-deps \
    "$SRC/trl-GDPO/trl-0.18.0-gdpo" "$SRC/trl-GDPO/open-r1" >>"$GDPO_ROOT/logs/install_venv.log" 2>&1 \
    || { tail -20 "$GDPO_ROOT/logs/install_venv.log" >&2; exit 1; }
"${UV[@]}" pip freeze --python "$PY" >"$GDPO_ROOT/venv_freeze.txt"

step "4/5 model and data (public, not gated)"
"$PY" - "$MODEL_SHA" "$GDPO_ROOT/pins.json" "$UPSTREAM_COMMIT" <<'EOF' || exit 1
import json, sys
from huggingface_hub import HfApi, snapshot_download
import datasets

want_sha, out, upstream = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi()
model = api.model_info("Qwen/Qwen2.5-1.5B-Instruct")
data = api.dataset_info("openai/gsm8k")
for info in (model, data):
    if info.gated not in (False, None):
        sys.exit(f"[install] {info.id} is gated ({info.gated}). This script accepts no terms on your behalf.")
if model.sha != want_sha:
    sys.exit(f"[install] Qwen2.5-1.5B-Instruct main is now {model.sha}, not {want_sha}. Check and update the pin.")
# Branch "main", so that refs/main exists: TRL and vLLM load the model by name, offline, at run time.
path = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", revision="main")
ds = datasets.load_dataset("openai/gsm8k", "main")
pins = {
    "upstream_commit": upstream,
    "model": {"id": model.id, "sha": model.sha, "license": "apache-2.0", "path_tail": path.split("/hub/")[-1]},
    "dataset": {"id": data.id, "sha": data.sha, "license": "mit",
                "rows": {k: v.num_rows for k, v in ds.items()}},
}
json.dump(pins, open(out, "w"), indent=1)
print(json.dumps(pins, indent=1))
EOF

step "5/5 check the imports"
"$PY" -c "
import torch, vllm, transformers, trl, deepspeed, flash_attn, accelerate, datasets
import open_r1.rewards, open_r1.configs
print('torch', torch.__version__, 'vllm', vllm.__version__, 'transformers', transformers.__version__)
print('trl', trl.__version__, 'deepspeed', deepspeed.__version__, 'flash_attn', flash_attn.__version__)
print('accelerate', accelerate.__version__, 'datasets', datasets.__version__)
from trl import GRPOConfig
assert 'apply_gdpo' in GRPOConfig.__dataclass_fields__, 'this trl has no apply_gdpo'
print('apply_gdpo field: present')
" || exit 1
step "done"
