#!/usr/bin/env python3
"""Pinned models and datasets of the post-training lesson (ours), and the paths that every script uses.

Run it with the lesson environment (install_env.sh does):

    python pins.py download     # fetch every pin into $HF_HOME
    python pins.py check        # verify that every pin is in the cache, offline
"""

from __future__ import annotations

import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = pathlib.Path(os.environ.get("PT_ROOT") or pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "post_training")
COOKBOOK = ROOT / "cookbook"
COOKBOOK_COMMIT = "2c14662349b2487a4f369ee4176f2729a9e989d8"

# repository -> (commit, license tag on the Hub). All of them are open (not gated) on 2026-12-16.
MODELS = {
    "Qwen/Qwen3.5-0.8B": ("2fc06364715b967f1860aea9cf38778875588b17", "apache-2.0"),
    "Qwen/Qwen3.5-0.8B-Base": ("dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", "apache-2.0"),
    "Qwen/Qwen3.5-2B": ("15852e8c16360a2fea060d615a32b45270f8a8fc", "apache-2.0"),
}
DATASETS = {
    "openai/gsm8k": ("740312add88f781978c0658806c59bc2815b9866", "mit"),
    "HuggingFaceH4/no_robots": ("e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b", "cc-by-nc-4.0"),
    "nvidia/HelpSteer3": ("f6d145777bcbde96137596340fab89793acd1031", "cc-by-4.0"),
    "zwhe99/DeepMath-103K": ("5cf055d1fe3d7a2eb19719ac020211469736ae44", "mit"),
    "allenai/RLVR-IFeval": ("47c03c73621c4aab2b824b7818681117d662770e", "odc-by"),
    "nlile/24-game": ("0106b176e4648061d60c32ddb85ac0816699652d", "apache-2.0"),
}

BUILD = [("openai/gsm8k", "main"), ("HuggingFaceH4/no_robots", None), ("nvidia/HelpSteer3", None),
         ("zwhe99/DeepMath-103K", "default"), ("allenai/RLVR-IFeval", None), ("nlile/24-game", "default")]


def model_path(name: str) -> str:
    """Local snapshot folder of a pinned model. The cookbook and vLLM both read this path."""
    from huggingface_hub import snapshot_download

    return snapshot_download(name, revision=MODELS[name][0], local_files_only=True)


def patch_datasets() -> None:
    """Make `datasets.load_dataset` use the pinned revision of each dataset. The cookbook names no revision."""
    import datasets

    if getattr(datasets.load_dataset, "_pinned", False):
        return
    original = datasets.load_dataset

    def load_dataset(path, *args, **kwargs):
        if path in DATASETS:
            kwargs.setdefault("revision", DATASETS[path][0])
        return original(path, *args, **kwargs)

    load_dataset._pinned = True
    datasets.load_dataset = load_dataset


def download() -> None:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    for kind, table in (("model", MODELS), ("dataset", DATASETS)):
        for name, (revision, license_tag) in table.items():
            info = api.repo_info(name, repo_type=kind, revision=revision)
            tags = [t.removeprefix("license:") for t in (info.tags or []) if t.startswith("license:")]
            if info.gated or tags != [license_tag]:
                raise SystemExit(f"{name}: gated={info.gated}, license {tags}: stop, no license is accepted here")
            path = pathlib.Path(snapshot_download(name, repo_type=kind, revision=revision))
            # The cookbook names no revision, so it reads the branch `main`. In this private cache, main is the pin.
            (path.parents[1] / "refs").mkdir(exist_ok=True)
            (path.parents[1] / "refs" / "main").write_text(revision)
            print(f"[pins] {kind} {name}@{revision[:7]} ({license_tag}) -> {path}", flush=True)


    patch_datasets()
    import datasets

    for name, config in BUILD:            # build the Arrow files one time, so that the jobs can run offline
        datasets.load_dataset(name, config)


def check() -> None:
    from huggingface_hub import snapshot_download

    for kind, table in (("model", MODELS), ("dataset", DATASETS)):
        for name, (revision, _) in table.items():
            snapshot_download(name, repo_type=kind, revision=revision, local_files_only=True)
    print(f"[pins] {len(MODELS)} models and {len(DATASETS)} datasets are in the cache")


if __name__ == "__main__":
    {"download": download, "check": check}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
