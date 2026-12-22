"""Download and unpack the OmniWorld-Game geometric-prediction benchmark (ours, Apache-2.0).

The dataset is CC BY-NC-SA 4.0 and holds frames of commercial games: it stays in $IMV_DATA, never in git
and never on a public hub. The whole dataset is 30.75 TB; this script fetches only the metadata (67 MB) and
the geometric-prediction benchmark (51 GB), pinned to one Hub revision, and refuses any other pattern.
It writes a SHA-256 manifest of the archives, unpacks only what the protocol needs (the first N frames of
depth and image, the camera files and the MP4 of each sequence, about 61 GB) and deletes the archives.

    python -m real2sim2real.benchmarks.omniworld.fetch download
    python -m real2sim2real.benchmarks.omniworld.fetch extract --frames 200 --workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ID = "InternRobotics/OmniWorld"
REVISION = "4e34897a2fcf8e1cc44b1ae8d2bbd0188c8f2841"
PATTERNS = ("metadata/*", "benchmark/geometric_prediction/*", "README.md")  # the only patterns allowed
MAX_GB = 150  # refuse a download when the folder would pass this size


def root() -> Path:
    """$IMV_DATA/omniworld (default ~/imv_data/omniworld)."""
    return Path(os.environ.get("IMV_DATA", str(Path.home() / "imv_data"))) / "omniworld"


def sha256(path: Path, block: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def folder_gb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e9 if path.exists() else 0.0


def download(out: Path) -> None:
    if folder_gb(out) + 51.0 > MAX_GB:
        raise SystemExit(f"[fetch] {out} holds {folder_gb(out):.0f} GB; 51 GB more would pass {MAX_GB} GB")
    cmd = ["hf", "download", REPO_ID, "--repo-type", "dataset", "--revision", REVISION, "--local-dir", str(out / "raw")]
    for p in PATTERNS:
        cmd += ["--include", p]
    subprocess.run(cmd, check=True)
    files = sorted(p for p in (out / "raw").rglob("*") if p.is_file() and ".cache" not in p.parts)
    lines = [f"{sha256(p)}  {p.relative_to(out / 'raw')}" for p in files]
    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    print(f"[fetch] {len(files)} files, manifest {out / 'MANIFEST.sha256'}")


def wanted(name: str, frames: int) -> bool:
    """True for the members that the protocol reads: camera files, the MP4, and frames 0 .. frames-1."""
    parts = name.split("/")
    if len(parts) == 2:
        return parts[1] in ("camera_poses.npy", "intrinsics.npy", "video.mp4")
    if len(parts) == 3 and parts[1] in ("depth", "image") and parts[2]:
        stem = parts[2].split(".")[0]
        return stem.isdigit() and int(stem) < frames
    return False


def extract_one(archive: str, dest: str, frames: int) -> tuple[str, int]:
    n = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.isfile() and wanted(member.name, frames) and ".." not in member.name:
                tar.extract(member, dest, filter="data")
                n += 1
    return Path(archive).name, n


def extract(out: Path, frames: int, workers: int, keep: bool = False) -> None:
    archives = sorted((out / "raw/benchmark/geometric_prediction").glob("*.tar.gz"))
    dest = out / f"bench_f{frames}"
    dest.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(extract_one, map(str, archives), [str(dest)] * len(archives), [frames] * len(archives)))
    (dest / "extract.json").write_text(json.dumps({"revision": REVISION, "frames": frames, "members": dict(done)}, indent=1))
    if not keep:  # the manifest keeps their hashes; `download` fetches them again at the same revision
        for a in archives:
            a.unlink()
    print(f"[fetch] {len(done)} sequences into {dest}; archives {'kept' if keep else 'deleted'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["download", "extract"])
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--keep-archives", action="store_true")
    a = ap.parse_args()
    out = root()
    out.mkdir(parents=True, exist_ok=True)
    download(out) if a.step == "download" else extract(out, a.frames, a.workers, a.keep_archives)


if __name__ == "__main__":
    main()
