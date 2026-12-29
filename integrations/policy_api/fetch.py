# SPDX-License-Identifier: Apache-2.0
"""Download the two videos (checked by SHA-256) and the three models (pinned revisions).

    python -m integrations.policy_api.fetch videos
    python -m integrations.policy_api.fetch models student florence
    python -m integrations.policy_api.fetch models teacher          # 406 GB

Each target folder gets a MANIFEST.json with the source, the revision or hash and the size.
Model downloads read HF_TOKEN from the environment if it is set; none of the three models needs it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time
import urllib.request

from integrations.policy_api import pins

USER_AGENT = "policy-api/1.0"


def sha256_file(path: pathlib.Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def fetch_video(name: str, out_dir: pathlib.Path = pins.VIDEO_DIR) -> pathlib.Path:
    """Download one video unless a file with the right hash is there. Raises on a wrong hash."""
    spec = pins.VIDEOS[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.mp4"
    if path.exists() and sha256_file(path) == spec["sha256"]:
        return path
    tmp = path.with_suffix(".part")
    req = urllib.request.Request(spec["url"], headers={"User-Agent": USER_AGENT})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    got = sha256_file(tmp)
    if got != spec["sha256"]:
        tmp.unlink()
        raise RuntimeError(f"{name}: SHA-256 {got} differs from the pinned {spec['sha256']}")
    tmp.rename(path)
    print(f"[fetch] {name}: {path.stat().st_size} bytes in {time.time() - t0:.1f} s, SHA-256 ok")
    return path


def fetch_videos() -> dict:
    manifest = {}
    for name, spec in pins.VIDEOS.items():
        path = fetch_video(name)
        manifest[name] = {"url": spec["url"], "sha256": spec["sha256"], "bytes": path.stat().st_size,
                          "file": path.name}
    (pins.VIDEO_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def fetch_model(key: str) -> pathlib.Path:
    from huggingface_hub import snapshot_download

    spec = pins.MODELS[key]
    out = pins.MODEL_DIR / key
    t0 = time.time()
    snapshot_download(repo_id=spec["repo"], revision=spec["revision"], local_dir=out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and ".cache" not in p.parts)
    manifest = {"repo": spec["repo"], "revision": spec["revision"], "license": spec["license"], "bytes": size}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(f"[fetch] {key}: {spec['repo']}@{spec['revision'][:10]} {size / 1e9:.1f} GB in {time.time() - t0:.0f} s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("videos", "models"))
    ap.add_argument("keys", nargs="*", help="models: teacher, student, florence (default: student florence)")
    args = ap.parse_args()
    if args.what == "videos":
        fetch_videos()
    else:
        for key in args.keys or ["student", "florence"]:
            fetch_model(key)


if __name__ == "__main__":
    main()
