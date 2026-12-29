"""Download the pinned models, the data set and the flash-attention kernel of the OpenRLHF lesson.

Run it one time on a machine with internet, with the lesson venv (install_env.sh calls it):

    $IMV_DATA/openrlhf/venv/bin/python reinforcement_learning/openrlhf/fetch.py

Everything goes to $OPENRLHF_ROOT/hf_home (default $IMV_DATA/openrlhf/hf_home), unless HF_HOME is set. The script
stops when a repository of PINS is gated or when its license tag differs from the expected one. It accepts no license
on your behalf. It writes $OPENRLHF_ROOT/pins.json, with the commit of the branch "main" on that day as main_now.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# repo id, kind, pinned commit, expected license tag of the card, role in the lesson
PINS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "model", "7ae557604adf67be50417f59c2c2f167def9a775", "apache-2.0",
     "base policy, reference model, start of the reward model"),
    ("Skywork/Skywork-Reward-V2-Qwen3-1.7B", "model", "e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc", "apache-2.0",
     "judge reward model 1 (not trained by us, not used in training)"),
    ("OpenAssistant/reward-model-deberta-v3-large-v2", "model", "c355404efa9ad2ad069f3a197cae0523c14244fc", "mit",
     "judge reward model 2 (not trained by us, not used in training)"),
    ("HuggingFaceH4/ultrafeedback_binarized", "dataset", "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85", "mit",
     "preference pairs and prompts"),
]
# transformers 5.22.2 loads FlashAttention 2 as a Hub kernel (transformers/modeling_flash_attention_utils.py,
# FLASH_ATTN_KERNEL_FALLBACK, version 4 for torch >= 2.10). License tag of the repository: bsd-3-clause.
KERNEL = ("kernels-community/flash-attn2", 4, "bsd-3-clause")


def root() -> Path:
    if os.environ.get("OPENRLHF_ROOT"):
        return Path(os.environ["OPENRLHF_ROOT"])
    return Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")) / "openrlhf"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-kernel", action="store_true", help="do not download the flash-attention kernel")
    args = ap.parse_args()
    base = root()
    os.environ.setdefault("HF_HOME", str(base / "hf_home"))
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    out = {"hf_home": "$OPENRLHF_ROOT/hf_home", "repos": []}
    for repo, kind, sha, lic, role in PINS:
        info = api.model_info(repo) if kind == "model" else api.dataset_info(repo)
        card = info.card_data.to_dict() if info.card_data else {}
        if info.gated not in (False, None):
            sys.exit(f"[fetch] {repo} is gated ({info.gated}). This script accepts no terms on your behalf.")
        if card.get("license") != lic:
            sys.exit(f"[fetch] {repo} has license tag {card.get('license')!r}, expected {lic!r}. Check it.")
        path = snapshot_download(repo, repo_type=kind, revision=sha)
        out["repos"].append({"id": repo, "kind": kind, "sha": sha, "license": lic, "role": role,
                             "main_now": info.sha, "path_tail": path.split("/hub/")[-1]})
        print(f"[fetch] {repo} {sha[:8]} ({lic}) -> {path}")
    if not args.skip_kernel:
        from kernels import get_kernel

        repo, version, lic = KERNEL
        # check_arch=False: the download machine may have an older GPU than the training nodes.
        mod = get_kernel(repo, version=version, check_arch=False)
        out["kernel"] = {"id": repo, "version": version, "license": lic, "module": Path(mod.__file__).parent.name}
        print(f"[fetch] kernel {repo} v{version} -> {mod.__file__}")
    (base / "pins.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[fetch] wrote {base / 'pins.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
