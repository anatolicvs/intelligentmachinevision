"""Give the openpi environment FFmpeg 7 shared libraries, without sudo. Standard library only.

Plain words. openpi reads LeRobot videos with `torchcodec`. torchcodec does not bring FFmpeg along: it looks for
the FFmpeg shared libraries of the system. The Maxwell nodes have none, so openpi's test
`test_with_real_dataset` failed with "Could not load libtorchcodec". This tool downloads one pinned FFmpeg build
and keeps only its FFmpeg libraries in one directory. Put that directory in LD_LIBRARY_PATH and torchcodec loads.

Which FFmpeg fits. torchcodec 0.4.0 (the version in the openpi environment) ships one decoder library for each
FFmpeg major version from 4 to 7. Each needs these file names (`readelf -d libtorchcodec_decoderN.so`):
  FFmpeg 4: libavutil.so.56 libavcodec.so.58 libavformat.so.58 libavdevice.so.58 libavfilter.so.7  libswscale.so.5 libswresample.so.3
  FFmpeg 5: libavutil.so.57 libavcodec.so.59 libavformat.so.59 libavdevice.so.59 libavfilter.so.8  libswscale.so.6 libswresample.so.4
  FFmpeg 6: libavutil.so.58 libavcodec.so.60 libavformat.so.60 libavdevice.so.60 libavfilter.so.9  libswscale.so.7 libswresample.so.4
  FFmpeg 7: libavutil.so.59 libavcodec.so.61 libavformat.so.61 libavdevice.so.61 libavfilter.so.10 libswscale.so.8 libswresample.so.5
torchcodec tries 7 first, then 6, 5 and 4. The pixi environment `media` of this repository has FFmpeg 9
(libavutil.so.61), so torchcodec 0.4.0 cannot use it.

Why this build. The FFmpeg libraries of conda-forge find their own dependencies (libdav1d, libx264, libssl, ...)
through `$ORIGIN`, the directory of the file. A directory of links to them breaks that search (tried here: 10 of
the dependencies of libavcodec were "not found"). The whole conda `lib` directory in LD_LIBRARY_PATH would work,
but it would also put its libstdc++, libssl and libz in front of the system ones for jax and torch.
The build below has the codecs linked into the FFmpeg libraries. `readelf -d` on the 7 libraries shows what they
need: each other, glibc (libc, libm, libdl, libpthread, librt, libmvec) and libgcc_s.so.1, which the nodes have
in /lib64. So the directory holds only FFmpeg libraries and shadows no other library.

Source: https://github.com/BtbN/FFmpeg-Builds (build scripts: MIT), release `autobuild-2026-07-31-14-10`,
file `ffmpeg-n7.1.5-12-g1fdbca85aa-linux64-lgpl-shared-7.1.tar.xz` (the LGPL variant of FFmpeg 7.1.5; its
LICENSE.txt is the GNU Lesser General Public License, version 3). Later releases of that page have no 7.1 build.
The SHA-256 below is the digest that the GitHub release API reports for that file.

Run (login node or any node with internet), from the repository root:
  python3 -I vla/tools/openpi_fetch_ffmpeg.py            # download, verify, unpack
  python3 -I vla/tools/openpi_fetch_ffmpeg.py --check    # only check that the directory is complete
Target: /data/dust/group/it/crystalsfirst/aytac/openpi/ffmpeg7/lib (change with --root).
Then: export LD_LIBRARY_PATH=/data/dust/group/it/crystalsfirst/aytac/openpi/ffmpeg7/lib:$LD_LIBRARY_PATH
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = "/data/dust/group/it/crystalsfirst/aytac/openpi/ffmpeg7"
RELEASE = "autobuild-2026-07-31-14-10"
NAME = "ffmpeg-n7.1.5-12-g1fdbca85aa-linux64-lgpl-shared-7.1.tar.xz"
URL = f"https://github.com/BtbN/FFmpeg-Builds/releases/download/{RELEASE}/{NAME}"
SHA256 = "f5f0ad52c6ee28a222eb10838c231469a10ad325f84063d3bc0aadf08164b3ec"
SIZE = 50494772
AGENT = {"User-Agent": "ffmpeg-fetch/1.0"}
# The file names that libtorchcodec_decoder7.so of torchcodec 0.4.0 asks the dynamic linker for.
NEEDED_FFMPEG_7 = ("libavutil.so.59", "libavcodec.so.61", "libavformat.so.61", "libavdevice.so.61", "libavfilter.so.10",
                   "libswscale.so.8", "libswresample.so.5")
# Only FFmpeg libraries and the license text leave the archive. Everything else (programs, headers, docs) stays inside.
LIBRARY = re.compile(r"^lib(avutil|avcodec|avformat|avdevice|avfilter|swscale|swresample|postproc)\.so(\.\d+)*$")


def wanted(member: tarfile.TarInfo) -> str | None:
    """Target file name for an archive member, or None to skip it.

    Accepts `<top>/lib/<FFmpeg library>` as a regular file, or as a link to a plain file name of the same kind,
    and `<top>/LICENSE.txt`. So no member can write outside the target directory or link out of it.
    """
    parts = member.name.split("/")
    if parts[0] in ("", ".", ".."):
        return None
    if len(parts) == 2 and parts[1] == "LICENSE.txt" and member.isfile():
        return "LICENSE.txt"
    if len(parts) != 3 or parts[1] != "lib" or not LIBRARY.match(parts[2]):
        return None
    if member.isfile():
        return parts[2]
    if member.issym() and LIBRARY.match(member.linkname):
        return parts[2]
    return None


def unpack(archive: Path, lib: Path) -> list[str]:
    """Copy the wanted members into `lib` (flat). Returns the sorted file names."""
    lib.mkdir(parents=True, exist_ok=True)
    names = []
    with tarfile.open(archive, "r:*") as tar:
        for member in tar:
            name = wanted(member)
            if name is None:
                continue
            target = lib / name
            if target.is_symlink() or target.exists():
                target.unlink()
            if member.issym():
                target.symlink_to(member.linkname)
            else:
                source = tar.extractfile(member)
                assert source is not None
                with source, target.open("wb") as out:
                    shutil.copyfileobj(source, out, 1 << 22)
                target.chmod(0o755 if name != "LICENSE.txt" else 0o644)
            names.append(name)
    return sorted(names)


def missing(lib: Path) -> list[str]:
    """The file names of NEEDED_FFMPEG_7 that do not resolve to a file in `lib`."""
    return [name for name in NEEDED_FFMPEG_7 if not (lib / name).is_file()]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--check", action="store_true", help="do not download; exit 1 if a library is missing")
    args = ap.parse_args()
    root = Path(args.root)
    lib = root / "lib"
    if args.check or not missing(lib):
        gone = missing(lib)
        print(f"[fetch_ffmpeg] {lib}: " + ("complete" if not gone else "missing " + " ".join(gone)))
        return 1 if gone else 0
    archive = root / "_download" / NAME
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not (archive.exists() and archive.stat().st_size == SIZE and sha256_of(archive) == SHA256):
        print(f"[fetch_ffmpeg] download {URL}", flush=True)
        partial = archive.with_name(archive.name + ".partial")
        with urllib.request.urlopen(urllib.request.Request(URL, headers=AGENT), timeout=600) as response, partial.open("wb") as out:  # noqa: S310
            for block in iter(lambda: response.read(1 << 22), b""):
                out.write(block)
        if partial.stat().st_size != SIZE or sha256_of(partial) != SHA256:
            print(f"[fetch_ffmpeg] ERROR: size or SHA-256 mismatch: {partial}", file=sys.stderr)
            return 2
        partial.replace(archive)
    names = unpack(archive, lib)
    gone = missing(lib)
    (root / "_fetch_manifest.json").write_text(json.dumps({
        "url": URL, "release": RELEASE, "sha256": SHA256, "bytes": SIZE, "license": "LGPL-3.0 build of FFmpeg 7.1.5, see lib/LICENSE.txt",
        "files": names, "needed_by_torchcodec_0_4_0_for_ffmpeg_7": list(NEEDED_FFMPEG_7), "missing": gone}, indent=1))
    print(f"[fetch_ffmpeg] {len(names)} files in {lib}" + ("" if not gone else "; missing " + " ".join(gone)))
    return 1 if gone else 0


if __name__ == "__main__":
    sys.exit(main())
