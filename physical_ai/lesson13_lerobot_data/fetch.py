"""Lesson 13: download the dataset tables that the data tests read (ours). Standard library only (Python 3.11).

Run once on a machine with internet (compute nodes may have none), from the repository root:
  pixi run --frozen -e pora python physical_ai/check.py fetch --lesson 13

It downloads the metadata and the data tables of seven LeRobot datasets from Hugging Face, without the videos
(about 7 MB). Each dataset is pinned to one commit. The script checks each file against the SHA-256 that Hugging
Face lists for it (or the git blob hash for small files), then the whole folder against TREE_SHA256 below.

  folder        repository on Hugging Face                              license      place
  pusht         lerobot/pusht                                           MIT          $IMV_DATA/physical_ai/lesson13/
  real_50       sreetz-nv/so101_teleop_vials_rack_left_real_50          Apache-2.0   $IMV_DATA/physical_ai/lesson13/
  real_2        sreetz-nv/so101_teleop_vials_rack_left_real_2           Apache-2.0   $IMV_DATA/physical_ai/lesson13/
  augment_02    sreetz-nv/so101_teleop_vials_rack_left_augment_02       Apache-2.0   $IMV_DATA/physical_ai/lesson13/
  cosmos_70     sreetz-nv/so101_teleop_vials_rack_left_cosmos_70        Apache-2.0   $IMV_DATA/physical_ai/lesson13/
  rack_left     sreetz-nv/so101_teleop_vials_rack_left                  none         private copy (see below)
  sim_and_real  sreetz-nv/so101_teleop_vials_rack_left_sim_and_real     none         private copy (see below)

A dataset without a license tag is course material without an open license. It goes to the private copy
third_party/_web/physical_ai_data/lesson13/ (git-ignored, like the private copy of the NVIDIA pages), or to
$PAI_PRIVATE_DATA/lesson13/ if that variable is set. The public repository never holds it.
Each dataset folder gets MANIFEST.json: repository, commit, license, date, and the size and SHA-256 of each file.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402

HF = "https://huggingface.co"
AGENT = "physical-ai-lessons-fetch/1.0"

# folder: (repository, commit, license tag on the hub or None, open license)
DATASETS = {
    "pusht": ("lerobot/pusht", "7628202a2180972f291ba1bc6723834921e72c19", "mit", True),
    "real_50": ("sreetz-nv/so101_teleop_vials_rack_left_real_50", "3d3df6709b0b4d8b605970b35d3cc947083f2626",
                "apache-2.0", True),
    "real_2": ("sreetz-nv/so101_teleop_vials_rack_left_real_2", "9d1a1388e29c23deff237ba92af2962505243020",
               "apache-2.0", True),
    "augment_02": ("sreetz-nv/so101_teleop_vials_rack_left_augment_02", "60c67b487f5f6e140dce3ae41610ba6537400105",
                   "apache-2.0", True),
    "cosmos_70": ("sreetz-nv/so101_teleop_vials_rack_left_cosmos_70", "4ade071b59846076dcd76b5a4d8f86dbf24a2901",
                  "apache-2.0", True),
    "rack_left": ("sreetz-nv/so101_teleop_vials_rack_left", "69802873f4a26bffb716fca1f4fb1bb0e3d2a07a", None, False),
    "sim_and_real": ("sreetz-nv/so101_teleop_vials_rack_left_sim_and_real",
                     "8b21a9f5a2ba65cfc789e57efe7b10ca33c80518", None, False),
}

# SHA-256 over the sorted lines "path sha256" of each folder. None: print the value instead of checking it.
TREE_SHA256 = {
    "pusht": "bb977db654f51686bbd35fe921e7ef54cbfbf6b052fedcd0626f36e03e1064d1",
    "real_50": "2630f277fee66aea2be5fdcc9cb523cf8d2f2d619b89cf9b3b447d631a86ecc3",
    "real_2": "f16123df1ef463275a22fc9ac31d0361ffbc7aec39d96f06aa2e2055fb79aabd",
    "augment_02": "6084d7764226a4092358839e935d5e3688aa811bc3a00b558b91779a04bb2033",
    "cosmos_70": "0cb7458486b913b00cf5bc2e5ea8af3f6cbaef7aee045cc4f24d443797712469",
    "rack_left": "0bc0fb93ca2e5bca4e8a239017cc42bd7a8b741d5db5792faf7b2e3be25790a6",
    "sim_and_real": "99c47b28a99fdd3e6bd5fe1bb7532b34e68736906e7ffe52bc1d88440a543d81",
}


def private_root() -> pathlib.Path:
    """The private data folder: $PAI_PRIVATE_DATA, else third_party/_web/physical_ai_data (git-ignored)."""
    env = os.environ.get("PAI_PRIVATE_DATA")
    return pathlib.Path(env).expanduser() if env else course.REPO / "third_party" / "_web" / "physical_ai_data"


def target_dir(name: str) -> pathlib.Path:
    open_license = DATASETS[name][3]
    return (course.data_dir(13) if open_license else private_root() / "lesson13") / name


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tree_digest(files: dict[str, str]) -> str:
    return hashlib.sha256("".join(f"{p} {h}\n" for p, h in sorted(files.items())).encode()).hexdigest()


def wanted(path: str) -> bool:
    """Metadata and data tables; no videos, no README, no git attributes."""
    return path.startswith(("meta/", "data/")) and path.endswith((".json", ".parquet"))


def fetch(name: str) -> bool:
    repo, commit, license_tag, _ = DATASETS[name]
    out = target_dir(name)
    listing = json.loads(get(f"{HF}/api/datasets/{repo}/revision/{commit}?blobs=true"))
    tags = [t.split(":", 1)[1] for t in listing.get("tags", []) if t.startswith("license:")]
    if (tags[0] if tags else None) != license_tag:
        print(f"  {name}: the license tag changed: {tags} (expected {license_tag})")
        return False
    files: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for entry in sorted(listing["siblings"], key=lambda e: e["rfilename"]):
        path = entry["rfilename"]
        if not wanted(path):
            continue
        file = out / path
        data = file.read_bytes() if file.is_file() else get(f"{HF}/datasets/{repo}/resolve/{commit}/{path}")
        sha256 = hashlib.sha256(data).hexdigest()
        lfs = entry.get("lfs") or {}
        ok = sha256 == lfs["sha256"] if "sha256" in lfs else git_blob_sha1(data) == entry.get("blobId")
        if not ok:
            print(f"  {name}: {path} does not match the hash that the hub lists")
            return False
        file.parent.mkdir(parents=True, exist_ok=True)
        if not file.is_file():
            file.write_bytes(data)
        files[path], sizes[path] = sha256, len(data)
    digest = tree_digest(files)
    pinned = TREE_SHA256.get(name)
    if pinned is not None and digest != pinned:
        print(f"  {name}: folder digest {digest} differs from the pinned {pinned}")
        return False
    manifest = {"repository": f"{HF}/datasets/{repo}", "commit": commit, "license": license_tag or "none",
                "date": dt.date.today().isoformat(), "tree_sha256": digest,
                "files": {p: {"sha256": h, "bytes": sizes[p]} for p, h in sorted(files.items())}}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    where = "$IMV_DATA/physical_ai/lesson13" if DATASETS[name][3] else "private copy"
    print(f"  {name:13} {len(files):3d} files, {sum(sizes.values()) / 1e6:6.2f} MB, {where}, tree {digest[:12]}"
          + ("" if pinned else "  (not pinned yet)"))
    return True


def main() -> int:
    bad = 0
    for name in DATASETS:
        try:
            bad += not fetch(name)
        except OSError as exc:
            print(f"  {name}: download failed: {exc}")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
