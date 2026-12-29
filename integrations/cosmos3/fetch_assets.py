"""Download the Cosmos 3 checkpoints and the LIBERO data that the lesson uses (ours).

Each item is a repository on Hugging Face. The tool first asks the public API for the
file list. It adds the sizes of the files that we need. It stops when one item is larger than the
limit. Only then it downloads. No token is sent: every item here is public and not gated.

    python integrations/cosmos3/fetch_assets.py --list                 # sizes only, no download
    python integrations/cosmos3/fetch_assets.py edge wan_vae           # download two items
    python integrations/cosmos3/fetch_assets.py --all

Run it with the Python of the cosmos environment (it has ``huggingface_hub``). ``--list`` needs the
standard library only. The sizes and licenses in ITEMS come from the Hugging Face API and from the
model cards, read on 2026-11-29.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("COSMOS_ROOT", Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "cosmos"))
API = "https://huggingface.co/api/{kind}s/{repo}?blobs=true"
LIMIT_GB = 80.0


@dataclass(frozen=True)
class Item:
    key: str
    repo: str
    kind: str                 # "model" or "dataset"
    include: tuple[str, ...]  # glob patterns of the files that we need; empty = all files
    target: str               # directory below COSMOS_ROOT, or "" for the Hugging Face cache ($HF_HOME)
    license: str              # as the model card or the dataset card states it
    use: str
    revision: str = "main"


ITEMS = (
    Item("edge", "nvidia/Cosmos3-Edge", "model", (), "", "OpenMDW-1.1 (card: 'released under the OpenMDW1.1')",
         "smallest base model: forward dynamics, inverse dynamics, policy on the Bridge sample"),
    Item("nano", "nvidia/Cosmos3-Nano", "model", (), "", "OpenMDW-1.1 (card: 'released under the OpenMDW1.1')",
         "base model with 15.75 billion parameters: the same samples as Edge, for the size comparison"),
    Item("wan_vae", "Wan-AI/Wan2.2-TI2V-5B", "model", ("Wan2.2_VAE.pth",), "", "Apache-2.0 (card metadata)",
         "video tokenizer of every Cosmos 3 generator", "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"),
    Item("libero_policy", "nvidia/cosmos3-nano-libero10-sft-exports", "model", ("iter2000/*", "README.md"),
         "checkpoints/cosmos3-nano-libero10-sft-exports", "NVIDIA Open Model License (card metadata: nvidia-open-model-license)",
         "Cosmos3-Nano action policy for LIBERO-10, 2,000 SFT iterations"),
    Item("libero_10", "nvidia/LIBERO_LeRobot_v3", "dataset", ("libero_10/*", "libero_10/**", "README.md"),
         "data/LIBERO_LeRobot_v3", "OpenMDW-1.1 (card metadata: openmdw1.1)",
         "379 LIBERO-10 demonstrations in LeRobot format, for the action statistics and the data lesson"),
)


def matches(name: str, patterns: tuple[str, ...]) -> bool:
    """True if the file name fits one of the glob patterns. No pattern means every file."""
    return not patterns or any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def selected_files(info: dict, patterns: tuple[str, ...]) -> list[tuple[str, int]]:
    """(file name, size in bytes) of the files of an API answer that fit the patterns."""
    return [(entry["rfilename"], int(entry.get("size") or 0)) for entry in info.get("siblings", []) if matches(entry["rfilename"], patterns)]


def check_item(info: dict, item: Item, limit_gb: float = LIMIT_GB) -> dict:
    """Size, gate and decision for one item. ``ok`` is False for a gated, empty or too large item."""
    files = selected_files(info, item.include)
    size_gb = sum(size for _, size in files) / 1e9
    gated = info.get("gated", False)
    reason = ""
    if gated not in (False, None):
        reason = f"gated ({gated}): needs a token and accepted terms"
    elif not files:
        reason = "no file fits the patterns"
    elif size_gb > limit_gb:
        reason = f"{size_gb:.1f} GB is more than the limit of {limit_gb:.0f} GB"
    return {"key": item.key, "repo": item.repo, "kind": item.kind, "files": len(files), "size_gb": round(size_gb, 2),
            "gated": gated, "sha": info.get("sha", ""), "ok": not reason, "reason": reason}


def fetch_info(item: Item) -> dict:
    """Ask the public API for the file list of a repository. No token."""
    request = urllib.request.Request(API.format(kind=item.kind, repo=item.repo), headers={"User-Agent": "asset-fetch/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def download(item: Item, root: Path) -> Path:
    """Download the selected files. ``token=False``: the request carries no credential."""
    from huggingface_hub import snapshot_download

    arguments = dict(repo_id=item.repo, repo_type=item.kind, revision=item.revision, token=False,
                     allow_patterns=list(item.include) or None)
    if item.target:
        arguments["local_dir"] = str(root / item.target)
    return Path(snapshot_download(**arguments))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("keys", nargs="*", help="items to download: " + ", ".join(item.key for item in ITEMS))
    parser.add_argument("--all", action="store_true", help="download every item")
    parser.add_argument("--list", action="store_true", help="print the sizes and do not download")
    parser.add_argument("--limit-gb", type=float, default=LIMIT_GB)
    parser.add_argument("--json", type=Path, default=None, help="write the size check to this file")
    args = parser.parse_args(argv)

    known = {item.key: item for item in ITEMS}
    unknown = [key for key in args.keys if key not in known]
    if unknown:
        parser.error(f"unknown item: {unknown}")
    chosen = list(ITEMS) if args.all or (args.list and not args.keys) else [known[key] for key in args.keys]
    if not chosen:
        parser.error("name an item, or use --all or --list")

    rows = []
    for item in chosen:
        row = check_item(fetch_info(item), item, args.limit_gb)
        row.update(license=item.license, use=item.use)
        rows.append(row)
        state = "ok" if row["ok"] else "STOP: " + row["reason"]
        print(f"[fetch_assets] {item.key:14s} {item.repo:45s} {row['files']:4d} files {row['size_gb']:7.2f} GB  {state}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=2) + "\n")
    if not all(row["ok"] for row in rows):
        return 2
    if args.list:
        return 0
    for item in chosen:
        path = download(item, ROOT)
        print(f"[fetch_assets] {item.key}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
