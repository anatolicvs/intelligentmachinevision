"""Download the released weights, the metric depth model and single TartanAir trajectories.

    python -m perception.rememsplat.fetch weights   --out $IMV_DATA/rememsplat/weights
    python -m perception.rememsplat.fetch depth     --out DIR
    python -m perception.rememsplat.fetch tartanair --out DIR --list FILE --frames 768
    python -m perception.rememsplat.fetch tartanair --out DIR --list FILE --frames 384 --version 1

Standard library only, no account and no token. Every commit is pinned.

* `weights`: rememsplat_generator.tar (6.47 GB) and rememsplat_refiner.pt (61 MB) of Hugging Face honggyuAn/ReMemSplat.
  License CC BY-NC 4.0: non-commercial use only. The generator file contains the Depth Anything 3 Giant weights.
* `depth`: DA3NESTED-GIANT-LARGE (6.76 GB), the metric depth model of the upstream protocol. License CC BY-NC 4.0.
* `tartanair`: left pictures and poses of the named trajectories. The authors publish TartanAir (V1) and TartanAir V2
  under CC BY 4.0 and host both on Hugging Face without a login. One environment is a zip file of up to 15 GB, and one
  protocol run needs 768 pictures of it. This script reads the directory of the remote zip file with HTTP range
  requests and then copies only the needed pictures. zipfile checks the CRC-32 of each picture.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import http.client
import io
import os
import re
import struct
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

HUB = "https://huggingface.co"
WEIGHTS = {  # file: (repository, commit, SHA-256)
    "rememsplat_generator.tar": ("honggyuAn/ReMemSplat", "c89744f85fde63e19eaaf44223c732b42ec8c595",
                                 "e5a49ee98b5b5bb4ee1976d55a4ddf46cd4538f13438ffcdec969b3288f4b197"),
    "rememsplat_refiner.pt": ("honggyuAn/ReMemSplat", "c89744f85fde63e19eaaf44223c732b42ec8c595",
                              "75eb761f47e50fe6ddb6e0daffc857a96333cb9e59e667ec227c0b272ff2513e"),
}
DEPTH = {
    "config.json": ("depth-anything/DA3NESTED-GIANT-LARGE", "8615eefb62f2db4f8d6ebaa59160086981672829", None),
    "model.safetensors": ("depth-anything/DA3NESTED-GIANT-LARGE", "8615eefb62f2db4f8d6ebaa59160086981672829",
                          "8899faf998dedbc230261ab736fa57015280727399429122d44d4f9e7aac2ddd"),
}
TARTANAIR = {  # version: (data set repository, commit)
    1: ("theairlabcmu/tartanair", "65e00180ea952475878a748543e11e9ec20beaac"),
    2: ("theairlabcmu/tartanair2", "0d2d145e973832742a2aaa04b7d2ebffc8d82817"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


class Remote:
    """One file of the Hub, read in byte ranges. The Hub answers the first request with a redirect to a storage server.
    All later requests go to that address, so thousands of small reads cost one request of the Hub. The address has a
    time limit: after an error this class asks the Hub again."""

    def __init__(self, url: str):
        self.url = url
        self.resolve()

    def resolve(self) -> None:
        head = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(head, timeout=60) as r:
            self.address, self.size = r.geturl(), int(r.headers["Content-Range"].split("/")[1])

    def read(self, start: int, end: int, tries: int = 6) -> bytes:
        """The bytes [start, end), cut at the end of the file."""
        end = min(end, self.size)
        for k in range(tries):
            try:
                req = urllib.request.Request(self.address, headers={"Range": f"bytes={start}-{end - 1}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) == end - start:
                    return data
                raise OSError(f"asked for {end - start} bytes, got {len(data)}")
            except (OSError, http.client.HTTPException):
                if k == tries - 1:
                    raise
                time.sleep(2 * (k + 1))
                self.resolve()
        raise AssertionError


def get(url: str, dst: Path, digest: str | None, workers: int = 8, part: int = 1 << 26) -> str:
    """Fetch one large file in parallel parts. An existing file with the right digest stays."""
    if dst.exists() and (digest is None or sha256(dst) == digest):
        return "kept"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp, remote = dst.with_name(f"{dst.name}.{os.getpid()}.part"), Remote(url)
    with open(tmp, "wb") as f:
        f.truncate(remote.size)

    def copy(start: int) -> None:
        data = remote.read(start, start + part)
        with open(tmp, "r+b") as f:
            f.seek(start)
            f.write(data)

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(copy, range(0, remote.size, part)))
    if digest is not None and sha256(tmp) != digest:
        tmp.unlink()
        raise OSError(f"wrong SHA-256 for {url}")
    tmp.rename(dst)
    return "fetched"


class RemoteFile(io.RawIOBase):
    """A read-only file object over HTTP range requests, enough for zipfile to read the directory of the archive."""

    def __init__(self, read_range, size: int, block: int = 1 << 20):
        self.read_range, self.size, self.block, self.pos, self.cache = read_range, size, block, 0, {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer) -> int:
        b = self.pos // self.block
        if self.pos >= self.size:
            return 0
        if b not in self.cache:
            self.cache[b] = self.read_range(b * self.block, min((b + 1) * self.block, self.size))
        lo = self.pos - b * self.block
        piece = self.cache[b][lo: lo + len(buffer)]
        buffer[: len(piece)] = piece
        self.pos += len(piece)
        return len(piece)


def member(read_range, info: zipfile.ZipInfo) -> bytes:
    """One file of a remote zip archive with one request: local header, name, extra field and data."""
    slack = 30 + len(info.filename.encode()) + 1024
    raw = read_range(info.header_offset, info.header_offset + slack + info.compress_size)
    if raw[:4] != b"PK\x03\x04":
        raise OSError(f"no local header for {info.filename}")
    name, extra = struct.unpack("<HH", raw[26:30])
    body = raw[30 + name + extra: 30 + name + extra + info.compress_size]
    data = body if info.compress_type == zipfile.ZIP_STORED else zlib.decompress(body, -15)
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise OSError(f"wrong CRC-32 for {info.filename}")
    return data


def even_sample(n: int, frames: int) -> list[int]:
    """`frames` indices at equal distance from 0 to n - 1: numpy.linspace(0, n - 1, frames).round()."""
    if frames <= 0 or n <= frames:
        return list(range(n))
    step = (n - 1) / (frames - 1)
    return [round(i * step) for i in range(frames - 1)] + [n - 1]


def read_list(path: Path) -> list[tuple[str, int]]:
    """(trajectory, number of its frames) for each line of an upstream list file."""
    lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return [(x[0], int(x[1])) for x in lines]


def wanted(names: list[str], trajectory: str, version: int, frames: int) -> tuple[list[str], str]:
    """(pictures, pose file) of one trajectory inside an archive.

    The pictures are the `frames` first ones (V1) or an even sample of the whole trajectory (V2), as upstream does."""
    folder, pose = ("image_left", "pose_left.txt") if version == 1 else ("image_lcam_front", "pose_lcam_front.txt")
    rx = re.compile(rf"(?:^|/){re.escape(trajectory.split('/')[-1])}/{folder}/[^/]+\.png$")
    pictures = sorted(n for n in names if rx.search(n))
    if not pictures:
        raise FileNotFoundError(f"no pictures of {trajectory}")
    keep = range(min(frames or len(pictures), len(pictures))) if version == 1 else even_sample(len(pictures), frames)
    return [pictures[i] for i in keep], f"{trajectory.split('/')[-1]}/{pose}"


def fetch_trajectory(out: Path, trajectory: str, version: int, frames: int, workers: int) -> str:
    """Write OUT/<trajectory>/<picture folder>/*.png and the pose file in the layout that the upstream code reads.

    The pose file keeps only the rows of the copied pictures, so that the upstream loader pairs them by position."""
    env, level, _ = trajectory.split("/")
    repo, commit = TARTANAIR[version]
    file = "image_left.zip" if version == 1 else "image_lcam_front.zip"
    url = f"{HUB}/datasets/{repo}/resolve/{commit}/{env}/{level}/{file}"
    dst, t0 = out / trajectory, time.time()
    if (dst / "COMPLETE").exists() and (dst / "COMPLETE").read_text() == str(frames):
        return f"{trajectory}: kept"
    dst.mkdir(parents=True, exist_ok=True)

    remote = Remote(url)
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(remote.read, remote.size))) as z:
        infos = {i.filename: i for i in z.infolist()}
    pictures, pose = wanted(list(infos), trajectory, version, frames)
    total = sorted(n for n in infos if n.rsplit("/", 1)[0] == pictures[0].rsplit("/", 1)[0] and n.endswith(".png"))
    pose = next(n for n in infos if n.endswith(pose))
    rows = [r for r in member(remote.read, infos[pose]).decode().splitlines() if r.strip()]
    if len(rows) != len(total):
        raise ValueError(f"{trajectory}: {len(total)} pictures and {len(rows)} poses")
    position = {n: i for i, n in enumerate(total)}
    folder = dst / pictures[0].split("/")[-2]
    folder.mkdir(parents=True, exist_ok=True)

    def copy(n: str) -> int:
        data = member(remote.read, infos[n])
        (folder / n.split("/")[-1]).write_bytes(data)
        return len(data)

    with cf.ThreadPoolExecutor(workers) as ex:
        size_mb = sum(ex.map(copy, pictures)) / 1e6
    (dst / pose.split("/")[-1]).write_text("\n".join(rows[position[n]] for n in pictures) + "\n")
    (dst / "COMPLETE").write_text(str(frames))
    return f"{trajectory}: {len(pictures)} of {len(total)} pictures, {size_mb:.0f} MB, {time.time() - t0:.0f} s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["weights", "depth", "tartanair"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--list", type=Path, help="file with one trajectory name for each line")
    ap.add_argument("--version", type=int, default=2, choices=[1, 2], help="TartanAir version")
    ap.add_argument("--frames", type=int, default=768, help="pictures of each trajectory (0: all)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    if a.what == "tartanair":
        for t, _ in read_list(a.list)[a.shard::a.num_shards]:
            print(fetch_trajectory(a.out, t, a.version, a.frames, a.workers), flush=True)
        return
    for name, (repo, commit, digest) in (WEIGHTS if a.what == "weights" else DEPTH).items():
        state = get(f"{HUB}/{repo}/resolve/{commit}/{name}", a.out / name, digest, a.workers)
        print(f"{state}: {a.out / name}", flush=True)


if __name__ == "__main__":
    main()
