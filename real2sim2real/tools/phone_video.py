"""One real iPhone video from the public WildRGB-D data set, without its 40 GB archive.

WildRGB-D (Xia et al., CVPR 2024, MIT license) holds iPhone videos around everyday objects. The phone sat on an arm
that a hidden turntable moved around the table (supplement of the paper, "Video recording details"). The archives sit
on the Hugging Face Hub, one ZIP per kind of object. A ZIP keeps its table of contents at the end, so this tool reads
that table, then only the bytes of one video.

    python -m real2sim2real.tools.phone_video tomato 000 --out phone

Result: phone/tomato_000.mp4 (what a phone would give you) and phone/tomato_000/ with the depth pictures of the phone
and the camera path. The authors computed this path from the colour and depth pictures (SLAM). The pipeline never
reads that folder. It is there to check the pipeline.
"""
from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

URL = "https://huggingface.co/hongchi/wildrgbd/resolve/main/{kind}.zip"
FPS = 30


def _get(url: str, first: int, last: int, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"}), timeout=60) as r:
                data = r.read()
            if len(data) == last - first + 1:
                return data
        except OSError:
            if attempt == tries - 1:
                raise
    raise OSError(f"bytes {first}-{last} of {url} did not arrive")


class RemoteFile(io.RawIOBase):
    """A file on a web server that zipfile can read as if it were local."""

    def __init__(self, url: str):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.url, self.size, self.pos = r.url, int(r.headers["Content-Length"]), 0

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
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        buffer[:n] = _get(self.url, self.pos, self.pos + n - 1)
        self.pos += n
        return n


def member(url: str, info: zipfile.ZipInfo) -> bytes:
    """The content of one ZIP member, checked against the checksum in the archive."""
    head = _get(url, info.header_offset, info.header_offset + 29)
    start = info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
    data = _get(url, start, start + info.compress_size - 1) if info.compress_size else b""
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != info.CRC:
        raise OSError(f"checksum of {info.filename} is wrong")
    return data


def fetch(kind: str, number: str, out: Path, workers: int = 12) -> Path:
    """Download one video. Files that are already there stay. Returns the path of the MP4."""
    from PIL import Image

    from ..openarm.synthetic_video import write_video
    video, folder = Path(out) / f"{kind}_{number}.mp4", Path(out) / f"{kind}_{number}"
    if video.exists():
        return video
    remote = RemoteFile(URL.format(kind=kind))
    with zipfile.ZipFile(io.BufferedReader(remote, 1 << 20)) as z:
        key = f"/scene_{number}/"
        jobs = [(i, folder / i.filename.split(key)[1]) for i in z.infolist() if key in i.filename and not i.is_dir()
                and ("/rgb/" in i.filename or "/depth/" in i.filename or i.filename.endswith(("cam_poses.txt", "metadata")))]
    if not jobs:
        raise FileNotFoundError(f"no video {number} in {kind}.zip")

    def one(job) -> None:
        info, path = job
        if not path.exists() or path.stat().st_size != info.file_size:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(member(remote.url, info))

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))
    frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in sorted((folder / "rgb").glob("*.png"))])
    write_video(frames, video, FPS)
    return video


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", help="for example tomato, banana, apple")
    ap.add_argument("number", help="three digits, for example 000")
    ap.add_argument("--out", type=Path, default=Path("phone"))
    a = ap.parse_args()
    print(fetch(a.kind, a.number, a.out))
