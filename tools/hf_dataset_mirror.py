"""Mirror a public Hugging Face dataset repo file by file (no token). Usage: python3 -I hf_dataset_mirror.py REPO OUT_DIR"""
import concurrent.futures as cf
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "dataset-mirror/1.0"}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        return r.read()


def tree(repo: str, path: str = "") -> list[dict]:
    q = urllib.parse.quote(path)
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{q}" if path else \
        f"https://huggingface.co/api/datasets/{repo}/tree/main"
    items = json.loads(get(url))
    files = []
    for it in items:
        if it["type"] == "directory":
            files += tree(repo, it["path"])
        else:
            files.append(it)
    return files


def fetch(repo: str, out: Path, item: dict) -> dict:
    rel = item["path"]
    dest = out / rel
    size = (item.get("lfs") or {}).get("size", item.get("size"))
    if not (dest.exists() and dest.stat().st_size == size):
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(rel)}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(get(url))
    data = dest.read_bytes()
    return {"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main() -> None:
    repo, out = sys.argv[1], Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    items = tree(repo)
    print(len(items), "files", sum((i.get("lfs") or {}).get("size", i.get("size", 0)) for i in items) / 1e9, "GB", flush=True)
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(lambda it: fetch(repo, out, it), items))
    (out / "_mirror_manifest.json").write_text(json.dumps({"repo": repo, "files": rows}, indent=1))
    print("done", len(rows), sum(r["bytes"] for r in rows) / 1e9, "GB")


if __name__ == "__main__":
    main()
