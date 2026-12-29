"""Fetch the pinned Hugging Face files of the lesson one time, check them, and build the local data folder (ours).

    PYTHONPATH=$DPR/src $DPR/venv/bin/python imitation_learning/diffusion_pusht_rerun/fetch.py

Run it on a machine with internet. The GPU job then reads only local files (HF_HUB_OFFLINE=1).

1. The data set lerobot/pusht at the pinned commit, into $DPR/hf_home (the Hugging Face cache).
2. The reference policy lerobot/diffusion_pusht at the pinned commit, into the same cache.
3. $DPR/data/lerobot/pusht/: the layout that the fork reads when the variable DATA_DIR is set
   (lerobot/common/datasets/utils.py lines 85 to 86, 119 to 120, 137 to 138, 154 to 155, 165 to 166):
   train/ (written by datasets.save_to_disk), meta_data/ and videos/ (links into the snapshot).
4. $DPR/FETCH_MANIFEST.json: the commits, the target of each branch at fetch time, the size and the SHA-256
   of each file, and the license field of each card.

Without DATA_DIR the fork calls load_dataset("lerobot/pusht", revision="v1.5") (utils.py line 104): a branch name,
which can move. build_data_dir() loads the snapshot of the pinned commit with the same card configuration and
writes it in the DATA_DIR layout. It checks that the written table is equal to the loaded table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pins  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_table(snapshot: Path) -> dict:
    """{relative path: {size, sha256}} for each file of a snapshot. The Hugging Face cache names the blob of a
    Git LFS file by its SHA-256: a mismatch between the name and the content stops the fetch."""
    table = {}
    for path in sorted(p for p in snapshot.rglob("*") if p.is_file()):
        digest = sha256_file(path)
        blob = Path(os.path.realpath(path)).name
        if len(blob) == 64 and blob != digest:
            raise SystemExit(f"[fetch] {path}: content SHA-256 {digest} but the LFS blob is {blob}")
        table[path.relative_to(snapshot).as_posix()] = {"size": path.stat().st_size, "sha256": digest}
    return table


def table_digest(table: dict) -> str:
    """One SHA-256 for a file table: the sorted paths with the SHA-256 of each file."""
    total = hashlib.sha256()
    for name in sorted(table):
        total.update(name.encode() + b"\0" + table[name]["sha256"].encode() + b"\n")
    return total.hexdigest()


def build_data_dir(snapshot: Path, data_dir: Path, repo_id: str) -> dict:
    """Write the DATA_DIR layout of the fork for one data set snapshot. Returns rows, columns and features.

    The snapshot folder holds README.md with the configuration `data_files: data/train-*`, as on the Hub.
    load_dataset(folder) reads the same configuration and the same features as load_dataset(repo_id).
    The Hugging Face cache holds each file as a link, and datasets skips links when it searches a local folder.
    Thus the function first copies README.md and the data files into a temporary folder.
    """
    import shutil
    import tempfile

    import datasets

    target = Path(data_dir) / repo_id
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(Path(snapshot) / "README.md", Path(tmp) / "README.md")
        (Path(tmp) / "data").mkdir()
        for path in sorted((Path(snapshot) / "data").glob("train-*")):
            shutil.copy(path, Path(tmp) / "data" / path.name)
        loaded = datasets.load_dataset(tmp, split="train")
    train = target / "train"
    if train.exists():
        shutil.rmtree(train)
    loaded.save_to_disk(str(train))
    for name in ("meta_data", "videos"):
        link = target / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path(snapshot) / name, target_is_directory=True)
    written = datasets.load_from_disk(str(train))
    if not written.data.table.equals(loaded.data.table) or written.features != loaded.features:
        raise SystemExit(f"[fetch] {train}: the written table differs from the loaded table")
    return {"rows": written.num_rows, "columns": written.column_names,
            "features": {key: repr(value) for key, value in written.features.items()}}


def branch_target(api, repo: str, repo_type: str, branch: str) -> str | None:
    refs = api.list_repo_refs(repo, repo_type=repo_type)
    return next((ref.target_commit for ref in refs.branches if ref.name == branch), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=pins.ROOT)
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(args.root / "hf_home"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # lerobot registers the feature type VideoFrame of the data set (video_utils.py line 242).
    import lerobot.common.datasets.video_utils  # noqa: F401
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    manifest = {"fork_commit": pins.FORK_COMMIT}

    data = pins.DATASET
    print(f"[fetch] data set {data['repo']} at {data['revision']}")
    snap = Path(snapshot_download(data["repo"], repo_type="dataset", revision=data["revision"]))
    table = file_table(snap)
    info = api.dataset_info(data["repo"], revision=data["revision"])
    main_info = api.dataset_info(data["repo"])
    built = build_data_dir(snap, args.root / "data", data["repo"])
    for key, got in (("parquet_sha256", table["data/train-00000-of-00001.parquet"]["sha256"]),
                     ("table_sha256", table_digest(table))):
        if got != data[key]:
            raise SystemExit(f"[fetch] {data['repo']}: {key} is {got}, pins.py says {data[key]}")
    if built["rows"] != data["frames"]:
        raise SystemExit(f"[fetch] {data['repo']}: {built['rows']} rows, pins.py says {data['frames']}")
    episodes = len([name for name in table if name.startswith("videos/")])
    manifest["dataset"] = {
        **data, "branch_target_at_fetch": branch_target(api, data["repo"], "dataset", data["branch"]),
        "license_at_revision": (info.card_data or {}).get("license"),
        "license_on_main": (main_info.card_data or {}).get("license"), "main_commit_at_fetch": main_info.sha,
        "video_files": episodes, "files": len(table), "bytes": sum(row["size"] for row in table.values()),
        "table_sha256": table_digest(table), "data_dir_train": built,
        "parquet": table["data/train-00000-of-00001.parquet"],
    }
    print(f"[fetch]   {len(table)} files, {manifest['dataset']['bytes'] / 1e6:.1f} MB, {built['rows']} rows")

    ref = pins.REFERENCE
    print(f"[fetch] reference policy {ref['repo']} at {ref['revision']}")
    snap_ref = Path(snapshot_download(ref["repo"], revision=ref["revision"], allow_patterns=ref["files"]))
    table_ref = file_table(snap_ref)
    model = table_ref["model.safetensors"]
    if model["size"] != ref["model_size"] or model["sha256"] != ref["model_sha256"]:
        raise SystemExit(f"[fetch] model.safetensors of {ref['repo']} differs from pins.py: {model}")
    if table_digest(table_ref) != ref["table_sha256"]:
        raise SystemExit(f"[fetch] the files of {ref['repo']} differ from pins.py: {table_digest(table_ref)}")
    info_ref = api.model_info(ref["repo"], revision=ref["revision"])
    manifest["reference"] = {
        **{key: ref[key] for key in ("repo", "branch", "revision")},
        "branch_target_at_fetch": branch_target(api, ref["repo"], "model", ref["branch"]),
        "license_at_revision": (info_ref.card_data or {}).get("license"),
        "files": table_ref, "table_sha256": table_digest(table_ref),
    }
    for kind in ("dataset", "reference"):
        entry = manifest[kind]
        moved = entry["branch_target_at_fetch"] != entry["revision"]
        print(f"[fetch]   branch {entry['branch']} -> {entry['branch_target_at_fetch']}"
              + ("  (moved since the pin: the run still uses the pinned commit)" if moved else "  (the pin)"))
    out = args.root / "FETCH_MANIFEST.json"
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"[fetch] done: {out}")


if __name__ == "__main__":
    main()
