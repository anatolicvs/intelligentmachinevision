"""Download the released weights and the RealEstate10K test chunks, with a SHA-256 check of every file.

    python3 -m perception.recosplat.fetch weights --out $IMV_DATA/recosplat/weights
    python3 -m perception.recosplat.fetch re10k   --out $IMV_DATA/recosplat/re10k

Standard library only, no account and no token.

* `weights`: recosplat.safetensors (4.49 GB) from the Hugging Face model repository of the authors. The model card
  states the MIT license. The commit is pinned.
* `re10k`: the test chunks of RealEstate10K in the pixelSplat format, which the upstream README names as the source
  for this data set. The pixelSplat server of the paper did not answer in December 2026, so this script reads an open
  copy on Hugging Face at a pinned commit. Only the chunks that hold a scene of the upstream index files are fetched
  (532 of 543 chunks, about 56 GB). The camera annotations of RealEstate10K are CC BY 4.0 (Google). The frames come
  from public videos, whose rights stay with their owners: use them for the evaluation and do not publish them.

The SHA-256 of each large file comes from the Hub (the Git LFS object id) at the pinned commit.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HUB = "https://huggingface.co"
WEIGHTS_REPO = "chfrn/ReCoSplat"
WEIGHTS_COMMIT = "5d0da4d3d2dd58f4fba8622098aa5894a38338f2"
WEIGHTS_FILE = "recosplat.safetensors"
WEIGHTS_SHA256 = "ed02be9f9a118e3e56031f80c6fd14cabf58fcfaa46472fea0846dde9ae23c52"
RE10K_REPO = "yiren-lu/re10k_pixelsplat"
RE10K_COMMIT = "e223003099b7504724dfd6886972b6f6fea5b76f"
PROTOCOLS = ("re10k_start_0_distance_None_ctx_64v_tgt_8v_sequential.json",
             "re10k_start_0_distance_None_ctx_128v_tgt_8v_sequential.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def get(url: str, dst: Path, digest: str | None = None, tries: int = 5) -> str:
    """Fetch one file. An existing file with the right digest stays. Returns 'kept' or 'fetched'."""
    if dst.exists() and (digest is None or sha256(dst) == digest):
        return "kept"
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
                while block := r.read(1 << 22):
                    f.write(block)
            if digest is not None and sha256(part) != digest:
                raise OSError(f"wrong SHA-256 for {url}")
            part.rename(dst)
            return "fetched"
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))
    raise AssertionError


def read_json(url: str):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def needed_chunks(index: dict[str, str], protocols: list[dict]) -> list[str]:
    """Chunk files that hold at least one scene of the protocols. index maps a scene key to its chunk file."""
    keys = {k for p in protocols for k, entry in p.items() if entry is not None}
    return sorted({index[k] for k in keys if k in index})


def fetch_weights(out: Path) -> None:
    url = f"{HUB}/{WEIGHTS_REPO}/resolve/{WEIGHTS_COMMIT}/{WEIGHTS_FILE}"
    state = get(url, out / WEIGHTS_FILE, WEIGHTS_SHA256)
    print(f"{state}: {out / WEIGHTS_FILE}, SHA-256 {WEIGHTS_SHA256}")


def fetch_re10k(out: Path, assets: Path, workers: int, limit: int, shard: int = 0, num_shards: int = 1) -> None:
    base = f"{HUB}/datasets/{RE10K_REPO}/resolve/{RE10K_COMMIT}/test"
    get(f"{base}/index.json", out / "index.json")
    index = json.loads((out / "index.json").read_text())
    chunks = needed_chunks(index, [json.loads((assets / p).read_text()) for p in PROTOCOLS])
    tree = read_json(f"{HUB}/api/datasets/{RE10K_REPO}/tree/{RE10K_COMMIT}/test?limit=1000")
    digest = {Path(f["path"]).name: f["lfs"]["oid"] for f in tree if "lfs" in f}
    chunks = chunks[shard::num_shards][: limit or None]
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        jobs = {ex.submit(get, f"{base}/{c}", out / "test" / c, digest[c]): c for c in chunks}
        for i, job in enumerate(cf.as_completed(jobs), 1):
            job.result()
            if i % 25 == 0 or i == len(chunks):
                print(f"{i}/{len(chunks)} chunks, {time.time() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["weights", "re10k"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--assets", type=Path, default=REPO / "third_party/ReCoSplat/assets/RE10K/nvs",
                    help="folder with the upstream index files of RealEstate10K")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="fetch only the first chunks (0: all)")
    ap.add_argument("--shard", type=int, default=0, help="fetch one part of the chunks, for a job on several nodes")
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    if a.what == "weights":
        fetch_weights(a.out)
    else:
        fetch_re10k(a.out, a.assets, a.workers, a.limit, a.shard, a.num_shards)


if __name__ == "__main__":
    main()
