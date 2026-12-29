"""Download the pinned Hugging Face files of the SageVLA-A2 lesson and check every hash (ours).

Run once on a node with internet, in the lesson environment, from the repository root:

    $SVLA/venv/bin/python -m vla.sagevla_a2.fetch            # download and check (about 21 GB)
    $SVLA/venv/bin/python -m vla.sagevla_a2.fetch --verify   # check sizes and the manifest only

Each repository lands in the Hugging Face cache $SVLA/hf_home/hub at its pinned revision. The script also
writes refs/main = that revision: upstream resolves "Qwen/Qwen3.5-4B" and the tokenizers with
snapshot_download(local_files_only=True), which reads refs/main. No file needs a token or a gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

from . import pins

HUB = pins.HF_HOME / "hub"
MANIFEST = pins.ROOT / "MANIFEST.json"
# SHA-256 of the large files, from the Hugging Face API (siblings[].lfs.sha256) at the pinned revisions.
EXPECTED_SHA256 = {
    ("base", "model.safetensors"): "c3ab001e58a0088ecd02261d3296619aa88115c33cd6f15de3841cc9da0a35b5",
    ("qwen", "model.safetensors-00001-of-00002.safetensors"):
        "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    ("qwen", "model.safetensors-00002-of-00002.safetensors"):
        "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
    ("qwen", "tokenizer.json"): "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    ("ibq", "IBQ_pretrain_16384.ckpt"): "0b057adeaac8a6e0c9b2864f998e930079eddeec68aab7ad7ece12c795bacd1f",
}


def sha256_file(p: pathlib.Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def snapshot_dir(key: str) -> pathlib.Path:
    spec = pins.HF[key]
    return HUB / ("models--" + spec["repo"].replace("/", "--")) / "snapshots" / spec["revision"]


def write_main_ref(key: str) -> None:
    spec = pins.HF[key]
    ref = HUB / ("models--" + spec["repo"].replace("/", "--")) / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(spec["revision"])


def fetch(key: str) -> dict:
    from huggingface_hub import snapshot_download

    spec = pins.HF[key]
    t = time.time()
    path = pathlib.Path(snapshot_download(spec["repo"], revision=spec["revision"], cache_dir=str(HUB)))
    write_main_ref(key)
    files = {}
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        rel = str(f.relative_to(path))
        files[rel] = {"size": f.stat().st_size, "sha256": sha256_file(f)}
        want = EXPECTED_SHA256.get((key, rel))
        if want and files[rel]["sha256"] != want:
            raise SystemExit(f"[fetch] {spec['repo']}/{rel}: sha256 {files[rel]['sha256']} != {want}")
    print(f"[fetch] {spec['repo']}@{spec['revision'][:8]}: {len(files)} files, "
          f"{sum(v['size'] for v in files.values()) / 1e9:.2f} GB, {time.time() - t:.0f} s", flush=True)
    return {"repo": spec["repo"], "revision": spec["revision"], "license": spec["license"], "files": files}


def verify() -> dict:
    """Check that every file of the manifest is in the cache with its size; return the manifest."""
    if not MANIFEST.is_file():
        raise SystemExit(f"[fetch] {MANIFEST} is missing: run `python -m vla.sagevla_a2.fetch` first")
    manifest = json.loads(MANIFEST.read_text())
    for key, entry in manifest["models"].items():
        if entry["revision"] != pins.HF[key]["revision"]:
            raise SystemExit(f"[fetch] {key}: manifest revision {entry['revision']} != pin {pins.HF[key]['revision']}")
        for rel, meta in entry["files"].items():
            p = snapshot_dir(key) / rel
            if not p.is_file() or p.stat().st_size != meta["size"]:
                raise SystemExit(f"[fetch] {p} is missing or has the wrong size")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="check sizes against the manifest only")
    parser.add_argument("--only", nargs="*", default=list(pins.HF), choices=list(pins.HF))
    args = parser.parse_args()
    if args.verify:
        verify()
        print(f"[fetch] verified {MANIFEST}")
        return 0
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.is_file() else {"models": {}}
    for key in args.only:
        manifest["models"][key] = fetch(key)
        MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"[fetch] wrote {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
