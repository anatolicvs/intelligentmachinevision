"""Download the pinned model packages and the DROID sample, and check every SHA-256.

    python -m vla.flux3_action.fetch                  # DROID packages, base encoders, Cosmos3-DROID sample
    python -m vla.flux3_action.fetch --verify         # checksums only, no download

Run `preflight` first: both Hub repositories are gated. The token comes from HF_TOKEN at run time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from vla.flux3_action import pins


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def droid_patterns(variants: list[str]) -> list[str]:
    pats = ["*.json", "*.md"]
    for v in variants:
        sub = pins.VARIANTS[v]["subfolder"]
        pats.append(f"{sub}/model.safetensors" if sub else "model.safetensors")
        pats.append(f"{sub}/*.json" if sub else "*.json")
    return pats


def verify_droid(variants: list[str]) -> dict:
    """Each package: model, config.json and config.native.json against its manifest.json."""
    out = {}
    for v in variants:
        d = pins.HUB_DIR / pins.VARIANTS[v]["subfolder"]
        manifest = json.loads((d / "manifest.json").read_text())["sha256"]
        files = {name: sha256(d / name) == digest for name, digest in manifest.items()}
        files["pin"] = manifest["model.safetensors"] == pins.VARIANTS[v]["sha256"]
        out[v] = files
    return out


def verify_base() -> dict:
    """Base files against the LFS SHA-256 that the Hub API reports at BASE_REVISION."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(pins.BASE_REPO, revision=pins.BASE_REVISION, files_metadata=True)
    out = {}
    for s in info.siblings:
        p = pins.BASE_DIR / s.rfilename
        if s.lfs is None or not p.exists():
            continue
        out[s.rfilename] = sha256(p) == s.lfs.sha256
    return out


def verify_dataset() -> dict:
    files = {**pins.DATASET_FILES, pins.FILTER_FILE: pins.FILTER_SHA256}
    return {f: (pins.DATA_DIR / f).exists() and sha256(pins.DATA_DIR / f) == d for f, d in files.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=list(pins.VARIANTS), choices=list(pins.VARIANTS))
    ap.add_argument("--verify", action="store_true", help="check the local files only")
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args(argv)

    if not args.verify:
        from huggingface_hub import hf_hub_download, snapshot_download

        snapshot_download(pins.DROID_REPO, revision=pins.DROID_REVISION, local_dir=pins.HUB_DIR,
                          allow_patterns=droid_patterns(args.variants), max_workers=4)
        snapshot_download(pins.BASE_REPO, revision=pins.BASE_REVISION, local_dir=pins.BASE_DIR,
                          allow_patterns=list(pins.BASE_FILES), max_workers=4)
        if not args.skip_data:
            snapshot_download(pins.DATASET_REPO, repo_type="dataset", revision=pins.DATASET_REVISION,
                              local_dir=pins.DATA_DIR, allow_patterns=list(pins.DATASET_FILES), max_workers=4)
            hf_hub_download(pins.FILTER_REPO, pins.FILTER_FILE, revision=pins.FILTER_REVISION, local_dir=pins.DATA_DIR)
    report = {"droid": verify_droid(args.variants), "base": verify_base()}
    if not args.skip_data:
        report["dataset"] = verify_dataset()
    (pins.ROOT / "FETCH_REPORT.json").write_text(json.dumps(report, indent=1))
    bad = [(group, name) for group, items in report.items() for name, ok in items.items()
           if not (all(ok.values()) if isinstance(ok, dict) else ok)]
    print(json.dumps(report, indent=1))
    if bad:
        print(f"[fetch] checksum mismatch or missing file: {bad}", file=sys.stderr)
        return 1
    print(f"[fetch] all checksums match: {pins.ROOT / 'FETCH_REPORT.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
