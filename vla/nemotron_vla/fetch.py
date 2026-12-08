"""Download the pinned model code and weights, check every hash, write models/MANIFEST.json (ours).

Run once on a node with internet (a login node), in the lesson environment:

    $NVLA/venv/bin/python -m vla.nemotron_vla.fetch            # download and check (about 18.5 GB)
    $NVLA/venv/bin/python -m vla.nemotron_vla.fetch --verify   # check only: sizes and the manifest

The GPU job runs `--verify` and then works offline (HF_HUB_OFFLINE=1).
No file needs a token: none of the pinned repositories has a gate.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pathlib
import shutil
import sys
import tarfile
import time
import urllib.request

from . import pins

MODELS = pins.path("models")
MANIFEST = MODELS / "MANIFEST.json"


def sha256_file(p: pathlib.Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def tree_digest(root: pathlib.Path) -> str:
    """SHA-256 over the sorted relative paths and the SHA-256 of each file: independent of archive packing."""
    h = hashlib.sha256()
    for p in sorted(q for q in root.rglob("*") if q.is_file()):
        h.update(str(p.relative_to(root)).encode() + b"\0" + sha256_file(p).encode() + b"\n")
    return h.hexdigest()


def radio_code_dir() -> pathlib.Path:
    return MODELS / "radio_code" / pins.RADIO_CODE["commit"]


def radio_weights_path() -> pathlib.Path:
    return MODELS / "radio_weights" / pins.RADIO_WEIGHTS["file"]


def nemotron_dir() -> pathlib.Path:
    return MODELS / "nemotron" / pins.NEMOTRON["revision"]


def fetch_radio_code() -> dict:
    out = radio_code_dir()
    if not out.is_dir():
        url = f"https://codeload.github.com/{pins.RADIO_CODE['repo']}/tar.gz/{pins.RADIO_CODE['commit']}"
        data = urllib.request.urlopen(url, timeout=120).read()
        tmp = out.with_name(out.name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            tar.extractall(tmp, filter="data")
        (top,) = list(tmp.iterdir())          # RADIO-<commit>/
        top.rename(out)
        tmp.rmdir()
    digest = tree_digest(out)
    expected = pins.RADIO_CODE.get("tree_sha256")
    if expected and digest != expected:
        raise SystemExit(f"[fetch] RADIO code tree digest {digest} != pinned {expected}")
    return {"path": str(out.relative_to(pins.ROOT)), "commit": pins.RADIO_CODE["commit"], "tree_sha256": digest}


def fetch_radio_weights() -> dict:
    from huggingface_hub import hf_hub_download
    w = pins.RADIO_WEIGHTS
    out = radio_weights_path()
    if not out.is_file():
        got = hf_hub_download(w["repo"], w["file"], revision=w["revision"], cache_dir=str(pins.path("hf_cache")))
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(got, out)
    size, digest = out.stat().st_size, sha256_file(out)
    if size != w["size"] or digest != w["sha256"]:
        raise SystemExit(f"[fetch] {out.name}: size {size} sha256 {digest} != pinned {w['size']} {w['sha256']}")
    return {"path": str(out.relative_to(pins.ROOT)), "revision": w["revision"], "sha256": digest, "size": size}


def fetch_nemotron() -> dict:
    from huggingface_hub import snapshot_download
    n = pins.NEMOTRON
    out = nemotron_dir()
    snapshot_download(n["repo"], revision=n["revision"], allow_patterns=n["allow_patterns"], local_dir=str(out),
                      cache_dir=str(pins.path("hf_cache")))
    files = {}
    for p in sorted(out.glob("*")):
        if p.is_file():
            files[p.name] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    for name, digest in n["sha256"].items():
        if files.get(name, {}).get("sha256") != digest:
            raise SystemExit(f"[fetch] {name}: sha256 {files.get(name, {}).get('sha256')} != pinned {digest}")
    return {"path": str(out.relative_to(pins.ROOT)), "revision": n["revision"], "files": files}


def verify() -> dict:
    """Check that the manifest exists and that each file still has its recorded size."""
    if not MANIFEST.is_file():
        raise SystemExit(f"[fetch] {MANIFEST} is missing. Run `python -m vla.nemotron_vla.fetch` on a login node.")
    m = json.loads(MANIFEST.read_text())
    w = pins.path(m["radio_weights"]["path"])
    if not w.is_file() or w.stat().st_size != pins.RADIO_WEIGHTS["size"]:
        raise SystemExit(f"[fetch] {w} is missing or has a wrong size")
    for name, rec in m["nemotron"]["files"].items():
        p = pins.path(m["nemotron"]["path"], name)
        if not p.is_file() or p.stat().st_size != rec["size"]:
            raise SystemExit(f"[fetch] {p} is missing or has a wrong size")
    if m["radio_code"]["commit"] != pins.RADIO_CODE["commit"] or m["nemotron"]["revision"] != pins.NEMOTRON["revision"]:
        raise SystemExit("[fetch] the manifest belongs to other pins. Run the fetch again.")
    return m


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="check only, no download")
    args = parser.parse_args()
    if args.verify:
        verify()
        print(f"[fetch] OK: {MANIFEST}")
        return 0
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    start = time.time()
    MODELS.mkdir(parents=True, exist_ok=True)
    manifest = {"radio_code": fetch_radio_code()}
    print(f"[fetch] RADIO code {manifest['radio_code']['commit'][:12]} tree {manifest['radio_code']['tree_sha256'][:12]}")
    manifest["radio_weights"] = fetch_radio_weights()
    print(f"[fetch] RADIO weights sha256 {manifest['radio_weights']['sha256'][:12]} OK")
    manifest["nemotron"] = fetch_nemotron()
    print(f"[fetch] Nemotron {len(manifest['nemotron']['files'])} files, 5 pinned hashes OK")
    manifest["seconds"] = round(time.time() - start, 1)
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"[fetch] wrote {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
