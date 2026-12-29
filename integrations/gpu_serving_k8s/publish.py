# SPDX-License-Identifier: Apache-2.0
"""A trained policy becomes a new version on Hugging Face: one commit and one tag. The cluster asks for this tag.

    HF_TOKEN=... python integrations/gpu_serving_k8s/publish.py CHECKPOINT/pretrained_model YOU/diffusion-pusht v3 [README.md]
"""
import json
import os
import pathlib
import shutil
import sys
import tempfile

from huggingface_hub import HfApi

FILES = ("config.json", "model.safetensors", "train_config.json",
         "policy_preprocessor.json", "policy_preprocessor_step_3_normalizer_processor.safetensors",
         "policy_postprocessor.json", "policy_postprocessor_step_0_unnormalizer_processor.safetensors")


def without_folders(x):
    """The settings of a training name folders of the machine. Nobody else needs them: keep the last part."""
    if isinstance(x, dict):
        return {k: without_folders(v) for k, v in x.items()}
    if isinstance(x, list):
        return [without_folders(v) for v in x]
    return pathlib.Path(x).name if isinstance(x, str) and x.startswith("/") else x


def main(folder: str, repo: str, tag: str, card: str = "") -> None:
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, exist_ok=True)
    if tag in {t.name for t in api.list_repo_refs(repo).tags}:
        sys.exit(f"{repo} has a version {tag} already. A version never changes: choose the next tag.")
    with tempfile.TemporaryDirectory() as out:
        for name in FILES:
            shutil.copyfile(pathlib.Path(folder, name), pathlib.Path(out, name))
        settings = pathlib.Path(out, "train_config.json")
        settings.write_text(json.dumps(without_folders(json.loads(settings.read_text())), indent=4) + "\n")
        if card:
            shutil.copyfile(card, pathlib.Path(out, "README.md"))
        commit = api.upload_folder(repo_id=repo, folder_path=out, commit_message=f"Version {tag}").oid
    api.create_tag(repo, tag=tag, revision=commit)
    print(f"https://huggingface.co/{repo}/tree/{tag}  commit {commit}")


if __name__ == "__main__":
    main(*sys.argv[1:])
