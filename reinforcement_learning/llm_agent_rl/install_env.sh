#!/usr/bin/env bash
# Builds the environment of the LLM agent RL lesson outside the repository and downloads the base models.
# Run it one time on a machine with internet, from the repository root:
#
#   bash reinforcement_learning/llm_agent_rl/install_env.sh
#
# What it writes, all under $LAR_ROOT (default $IMV_DATA/llm_agent_rl):
#   venv/       uv environment from reinforcement_learning/llm_agent_rl/env/uv.lock: CPython 3.12, torch 2.9.1
#               (CUDA 12.8 wheels), transformers 4.57.3, numpy, matplotlib, pytest
#   uv_python/  the CPython that uv downloads
#   hf_home/    Qwen/Qwen2.5-0.5B-Instruct at revision 7ae5576 and Qwen/Qwen2.5-1.5B-Instruct at 989aa79
#               (Apache-2.0, not gated). The script stops if a repository is gated or has another license tag.
#   venv_freeze.txt
#
# A Hugging Face token is optional. If ~/.config/hf/token.env exists, the script reads HF_TOKEN from it.
set -uo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${LAR_ROOT:-$IMV_DATA/llm_agent_rl}
LESSON=$REPO/reinforcement_learning/llm_agent_rl
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$ROOT/uv_python HF_HOME=$ROOT/hf_home PYTHONNOUSERSITE=1
unset PYTHONPATH
mkdir -p "$ROOT/logs" || exit 1
if [[ -f $HOME/.config/hf/token.env ]]; then set -a; source "$HOME/.config/hf/token.env"; set +a; fi

echo "[install] 1/2 locked environment -> $ROOT/venv"
UV_PROJECT_ENVIRONMENT=$ROOT/venv pixi exec uv sync --frozen --managed-python --python 3.12 \
    --project "$LESSON/env" >"$ROOT/logs/install_venv.log" 2>&1 || { tail -20 "$ROOT/logs/install_venv.log" >&2; exit 1; }
pixi exec uv pip freeze --python "$ROOT/venv/bin/python" >"$ROOT/venv_freeze.txt"

echo "[install] 2/2 base models -> $ROOT/hf_home"
"$ROOT/venv/bin/python" -I - <<'EOF' || exit 1
from huggingface_hub import HfApi, snapshot_download

PINS = {"Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
        "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"}
for repo, rev in PINS.items():
    info = HfApi().model_info(repo, revision=rev)
    tags = [t for t in (info.tags or []) if t.startswith("license:")]
    if info.gated or tags != ["license:apache-2.0"]:
        raise SystemExit(f"{repo}: gated={info.gated}, license tags {tags}: stop, no license is accepted here")
    path = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE"])
    print(repo, rev[:7], path)
EOF
echo "[install] done"
