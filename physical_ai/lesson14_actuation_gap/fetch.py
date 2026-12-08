"""Lesson 14: download the real SO-101 logs of SAGE and the calibration files of the workshop (ours).

Standard library only (Python 3.11). Run once on a machine with internet (compute nodes may have none), from the
repository root:
  pixi run --frozen -e pora python physical_ai/check.py fetch --lesson 14

  folder     repository (GitHub)                       commit    files                                    license
  sage/      isaac-sim2real/sage                       5b31cfa   output/real/so101/custom/<motion>/ (50     Apache-2.0
                                                                 motions x 4 files, 79.8 MB),
                                                                 motion_files/so101/custom/*.txt, configs
  workshop/  isaac-sim/Sim-to-Real-SO-101-Workshop     ce807d9   docker/real/scripts/calibration_stats.json, Apache-2.0
                                                                 docker/real/scripts/sample_callibrations/
                                                                 (16 files; the folder name is spelled so)
Place: $IMV_DATA/physical_ai/lesson14/. The script reads the file list of the pinned commit (one call of the GitHub
API), downloads each file from raw.githubusercontent.com, checks its git blob hash, and checks the whole folder
against TREE_SHA256. MANIFEST.json in each folder records repository, commit, license, date and the SHA-256 of
each file.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402

AGENT = "physical-ai-lessons-fetch/1.0"

# folder: (owner/repository, commit, license, path prefixes to keep)
SOURCES = {
    "sage": ("isaac-sim2real/sage", "5b31cfa35416d1300b5099557049bd8e9cb4507d", "Apache-2.0",
             ("output/real/so101/custom/", "motion_files/so101/custom/", "configs/so101_", "LICENSE")),
    "workshop": ("isaac-sim/Sim-to-Real-SO-101-Workshop", "ce807d99724cb65671abec01f908a2fcb4a6eab7", "Apache-2.0",
                 ("docker/real/scripts/calibration_stats.json", "docker/real/scripts/sample_callibrations/",
                  "LICENSE")),
}

# SHA-256 over the sorted lines "path sha256" of each folder. None: print the value instead of checking it.
TREE_SHA256 = {
    "sage": "13f2dea9713fca7c0f6a8556d8216ddbfa6329a7342f316fff240f5fdb5574d9",
    "workshop": "b86b8ce6c6ca0dfd6419c85d85e44bd1f94f1fc5a6acb6e7350bf046303bae0c",
}


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tree_digest(files: dict[str, str]) -> str:
    return hashlib.sha256("".join(f"{p} {h}\n" for p, h in sorted(files.items())).encode()).hexdigest()


def fetch(name: str) -> bool:
    repo, commit, license_name, keep = SOURCES[name]
    out = course.data_dir(14) / name
    tree = json.loads(get(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"))
    if tree.get("truncated"):
        print(f"  {name}: the GitHub file list is truncated")
        return False
    blobs = [e for e in tree["tree"] if e["type"] == "blob" and e["path"].startswith(keep)]
    files: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for entry in sorted(blobs, key=lambda e: e["path"]):
        path = entry["path"]
        file = out / path
        data = file.read_bytes() if file.is_file() else \
            get(f"https://raw.githubusercontent.com/{repo}/{commit}/{path}")
        if git_blob_sha1(data) != entry["sha"]:
            print(f"  {name}: {path} does not match its git blob hash")
            return False
        file.parent.mkdir(parents=True, exist_ok=True)
        if not file.is_file():
            file.write_bytes(data)
        files[path], sizes[path] = hashlib.sha256(data).hexdigest(), len(data)
    digest = tree_digest(files)
    pinned = TREE_SHA256.get(name)
    if pinned is not None and digest != pinned:
        print(f"  {name}: folder digest {digest} differs from the pinned {pinned}")
        return False
    manifest = {"repository": f"https://github.com/{repo}", "commit": commit, "license": license_name,
                "date": dt.date.today().isoformat(), "tree_sha256": digest,
                "files": {p: {"sha256": h, "bytes": sizes[p]} for p, h in sorted(files.items())}}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"  {name:9} {len(files):4d} files, {sum(sizes.values()) / 1e6:6.2f} MB, tree {digest[:12]}"
          + ("" if pinned else "  (not pinned yet)"))
    return True


def main() -> int:
    bad = 0
    for name in SOURCES:
        try:
            bad += not fetch(name)
        except OSError as exc:
            print(f"  {name}: download failed: {exc}")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
