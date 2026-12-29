#!/usr/bin/env bash
# Builds the verl environment outside the repository and downloads the pinned model and data.
# Run it one time on a machine with internet, from the repository root:
#
#   bash reinforcement_learning/verl/install_env.sh
#
# What it writes, all under $VERL_ROOT (default $IMV_DATA/verl):
#   src/        `git archive` of third_party/verl at the pinned commit (the clone stays clean)
#   src_gdpo_fix/  src/ with env/gdpo_v1_reward_keys.patch applied (only for the GDPO run)
#   venv/       the documented install of this commit: `uv sync --frozen --all-packages --extra fsdp --extra vllm`
#               from the upstream uv.lock (CPython 3.12, torch 2.14.0+cu130, vLLM 0.34.0, flash-attn 2.8.3)
#   hf_home/    Hugging Face cache: Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0) and openai/gsm8k (MIT), pinned revisions
#   data/gsm8k/ train.parquet and test.parquet from the upstream script examples/data_preprocess/gsm8k.py
#   uv_python/  the managed CPython of uv
#   venv_freeze.txt, pins.json
#
# The script accepts no license on your behalf. It stops if a Hugging Face repository is gated.
set -uo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
VERL_COMMIT=da2978ea1dff19a50f3e19606c31db41f785eb78      # verl-project/verl main on 2026-12-08
MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
MODEL_SHA=989aa7980e4cf806f80c7fef2b1adb7bc71aa306        # branch main on 2026-12-08
DATA_ID=openai/gsm8k
DATA_SHA=740312add88f781978c0658806c59bc2815b9866         # branch main on 2026-12-08
VERL_ROOT=${VERL_ROOT:-$IMV_DATA/verl}
SRC=$VERL_ROOT/src
VENV=$VERL_ROOT/venv
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$VERL_ROOT/uv_python
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300
export HF_HOME=$VERL_ROOT/hf_home
export PYTHONNOUSERSITE=1
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)
mkdir -p "$VERL_ROOT/logs" "$VERL_ROOT/data/gsm8k" || exit 1

step() { echo "[install] $(date +%H:%M:%S) $*"; }

step "1/5 upstream source $VERL_COMMIT -> $SRC"
git -C third_party/verl cat-file -e "$VERL_COMMIT^{commit}" 2>/dev/null \
    || { echo "[install] third_party/verl does not hold commit $VERL_COMMIT" >&2; exit 2; }
if [[ "$(cat "$SRC/.commit" 2>/dev/null)" != "$VERL_COMMIT" ]]; then
    rm -rf "$SRC.part" && mkdir -p "$SRC.part" || exit 1
    git -C third_party/verl archive "$VERL_COMMIT" | tar -x -C "$SRC.part" || exit 1
    rm -rf "$SRC" && mv "$SRC.part" "$SRC" && echo "$VERL_COMMIT" >"$SRC/.commit" || exit 1
fi

# A second copy with our GDPO fix (env/gdpo_v1_reward_keys.patch). Only the GDPO run puts it first on PYTHONPATH.
PATCH=$REPO/reinforcement_learning/verl/env/gdpo_v1_reward_keys.patch
rm -rf "$VERL_ROOT/src_gdpo_fix" && cp -a "$SRC" "$VERL_ROOT/src_gdpo_fix" \
    && (cd "$VERL_ROOT/src_gdpo_fix" && patch -p1 --quiet <"$PATCH") || exit 1

step "2/5 locked environment (extras fsdp, vllm) -> $VENV"
(cd "$SRC" && UV_PROJECT_ENVIRONMENT=$VENV "${UV[@]}" sync --frozen --all-packages --managed-python --python 3.12 \
    --extra fsdp --extra vllm --project "$SRC") >"$VERL_ROOT/logs/install_venv.log" 2>&1 \
    || { tail -20 "$VERL_ROOT/logs/install_venv.log" >&2; exit 1; }
PY=$VENV/bin/python
"${UV[@]}" pip freeze --python "$PY" >"$VERL_ROOT/venv_freeze.txt"

step "3/5 model and data (public, not gated), pinned revisions"
env -u PYTHONPATH "$PY" - "$MODEL_ID" "$MODEL_SHA" "$DATA_ID" "$DATA_SHA" <<'EOF' || exit 1
import sys
from huggingface_hub import HfApi, snapshot_download

model_id, model_sha, data_id, data_sha = sys.argv[1:5]
api = HfApi()
for repo, kind in ((model_id, "model"), (data_id, "dataset")):
    info = api.model_info(repo) if kind == "model" else api.dataset_info(repo)
    if info.gated not in (False, None):
        sys.exit(f"[install] {repo} is gated ({info.gated}). This script accepts no terms on your behalf.")
snapshot_download(model_id, revision=model_sha)
snapshot_download(data_id, repo_type="dataset", revision=data_sha)
print("[install] model and dataset in the cache")
EOF

step "4/5 GSM8K parquet files with the upstream script (unchanged)"
DATA_DIR=$(env -u PYTHONPATH "$PY" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$DATA_ID', repo_type='dataset', revision='$DATA_SHA'))")
(cd "$SRC" && env -u PYTHONPATH HF_HUB_OFFLINE=1 "$PY" examples/data_preprocess/gsm8k.py \
    --local_dataset_path "$DATA_DIR" --local_save_dir "$VERL_ROOT/data/gsm8k") || exit 1

step "5/5 versions"
env -u PYTHONPATH "$PY" - "$VERL_ROOT/pins.json" "$VERL_COMMIT" "$MODEL_ID" "$MODEL_SHA" "$DATA_ID" "$DATA_SHA" \
    "$VERL_ROOT/data/gsm8k" <<'EOF' || exit 1
import importlib.metadata as md, json, sys
import pyarrow.parquet as pq

out, commit, model_id, model_sha, data_id, data_sha, data_dir = sys.argv[1:8]
pkgs = ["torch", "vllm", "transformers", "ray", "flash-attn", "tensordict", "datasets", "TransferQueue",
        "flashinfer-python", "liger-kernel", "accelerate", "numpy"]
pins = {
    "verl_commit": commit,
    "install": "uv sync --frozen --all-packages --python 3.12 --extra fsdp --extra vllm",
    "python": sys.version.split()[0],
    "packages": {p: md.version(p) for p in pkgs},
    "model": {"id": model_id, "revision": model_sha, "license": "apache-2.0"},
    "dataset": {"id": data_id, "config": "main", "revision": data_sha, "license": "mit",
                "rows": {s: pq.ParquetFile(f"{data_dir}/{s}.parquet").metadata.num_rows for s in ("train", "test")}},
}
json.dump(pins, open(out, "w"), indent=1)
print(json.dumps(pins, indent=1))
EOF
step "done"
