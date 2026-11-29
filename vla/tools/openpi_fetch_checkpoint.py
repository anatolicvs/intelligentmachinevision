"""Fetch one public openpi checkpoint over HTTPS, with a size and hash check per file.

Plain words. openpi stores its checkpoints in the public bucket gs://openpi-assets. openpi's own downloader
(third_party/openpi/src/openpi/shared/download.py:108-121) calls `gsutil`, which this cluster does not have; without
`gsutil` it falls back to `gcsfs` (not tried here). openpi also sets its cache directory to mode 777
(download.py:25-29, 151-153). This tool reads the same public files through the
plain HTTPS endpoint of the bucket, keeps normal file modes, and proves each file with the hash that the bucket reports.

Hash. The bucket reports an MD5 for a normal object: standard library only. It reports no MD5 for a composite object
(an upload in parts, `componentCount` in the listing), only a CRC32C. `pi05_libero` has 6 such files. For them this
tool needs the `google_crc32c` package (in the pixi default environment); without it the tool stops, it never skips
the check.

Run (login node or any node with internet), from the repository root:
  python3 -I vla/tools/openpi_fetch_checkpoint.py pi05_droid --list           # only print the size
  python3 -I vla/tools/openpi_fetch_checkpoint.py pi05_droid                  # download and verify
Target: /data/dust/group/it/crystalsfirst/aytac/openpi/checkpoints/<name> (change with --root).
Then give that directory to openpi: `policy_config.create_trained_policy(config, "<target>")`.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET = "openpi-assets"
API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
ROOT = "/data/dust/group/it/crystalsfirst/aytac/openpi/checkpoints"
AGENT = {"User-Agent": "checkpoint-fetch/1.0"}


def list_objects(name: str) -> list[dict]:
    """All objects below checkpoints/<name>/: name, size, md5Hash and crc32c (base64). Folder markers (size 0, name ends in /) are dropped."""
    items, token = [], None
    while True:
        query = {"prefix": f"checkpoints/{name}/", "fields": "items(name,size,md5Hash,crc32c),nextPageToken", "maxResults": "1000"}
        if token:
            query["pageToken"] = token
        request = urllib.request.Request(f"{API}?{urllib.parse.urlencode(query)}", headers=AGENT)
        with urllib.request.urlopen(request, timeout=60) as response:
            page = json.load(response)
        items += [it for it in page.get("items", []) if not it["name"].endswith("/")]
        token = page.get("nextPageToken")
        if not token:
            return items


def md5_base64(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return base64.b64encode(digest.digest()).decode()


def crc32c_base64(path: Path) -> str:
    """CRC32C (Castagnoli) as the bucket prints it: 4 bytes, big-endian, base64. Not in the standard library."""
    try:
        import google_crc32c
    except ImportError as error:
        raise OSError("the bucket gives only a CRC32C for this file: run this tool in an environment with "
                      "google-crc32c, for example `pixi run --frozen python -I ...`") from error
    crc = google_crc32c.Checksum()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            crc.update(block)
    return base64.b64encode(crc.digest()).decode()


def hash_kind(item: dict) -> str:
    """'md5' when the bucket reports an MD5, 'crc32c' for a composite object (the bucket reports no MD5 for those)."""
    return "md5" if "md5Hash" in item else "crc32c"


def verified(path: Path, item: dict) -> bool:
    """True when the file has the size and the hash that the bucket reports."""
    if not path.exists() or path.stat().st_size != int(item["size"]):
        return False
    if hash_kind(item) == "md5":
        return md5_base64(path) == item["md5Hash"]
    return crc32c_base64(path) == item["crc32c"]


def fetch_one(item: dict, target: Path, prefix: str) -> tuple[str, str]:
    """Download one object unless a verified copy exists. Returns (relative name, 'kept' | 'fetched')."""
    relative = item["name"][len(prefix):]
    path = target / relative
    if verified(path, item):
        return relative, "kept"
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(item['name'])}"
    partial = path.with_name(path.name + ".partial")
    if verified(partial, item):  # a complete download from a run that stopped before the rename
        partial.replace(path)
        return relative, "kept"
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=600) as response, partial.open("wb") as out:
        for block in iter(lambda: response.read(1 << 22), b""):
            out.write(block)
    if not verified(partial, item):
        raise OSError(f"size or {hash_kind(item)} mismatch: {relative}")
    partial.replace(path)
    return relative, "fetched"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name", help="checkpoint name, for example pi05_droid or pi0_fast_droid")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--list", action="store_true", help="print the object count and total size, then stop")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    items = list_objects(args.name)
    if not items:
        print(f"no objects below gs://{BUCKET}/checkpoints/{args.name}/", file=sys.stderr)
        return 1
    total = sum(int(it["size"]) for it in items)
    print(f"{args.name}: {len(items)} files, {total / 1e9:.2f} GB")
    if args.list:
        return 0
    target = Path(args.root) / args.name
    prefix = f"checkpoints/{args.name}/"
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for relative, state in pool.map(lambda it: fetch_one(it, target, prefix), items):
            print(f"  {state:7s} {relative}", flush=True)
    (target / "_fetch_manifest.json").write_text(json.dumps(
        {"source": f"gs://{BUCKET}/checkpoints/{args.name}", "files": len(items), "bytes": total,
         "md5": {it["name"][len(prefix):]: it["md5Hash"] for it in items if hash_kind(it) == "md5"},
         "crc32c": {it["name"][len(prefix):]: it["crc32c"] for it in items if hash_kind(it) == "crc32c"}}, indent=1))
    print(f"verified {len(items)} files, {total / 1e9:.2f} GB -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
