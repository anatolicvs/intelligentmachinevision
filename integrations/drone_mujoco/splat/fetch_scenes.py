"""Download the Mip-NeRF 360 captures (Barron et al. 2022, arXiv 2111.12077) and extract the scenes of the lesson.

License: CC BY 4.0, as stated on the SMERF project page (https://smerf-3d.github.io/, section "Datasets"),
which redistributes the same captures. The Mip-NeRF 360 page itself states no license; see README section 6.
Two scenes (flowers, treehill) are not in the public archive; their placeholder text files come with it.

Usage (repository root):
  python -m integrations.drone_mujoco.splat.fetch_scenes                 # garden and room, about 12 GB download
  python -m integrations.drone_mujoco.splat.fetch_scenes --scenes garden room bicycle
"""

from __future__ import annotations

import argparse
import os
import subprocess
import zipfile
from pathlib import Path

URL = "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path,
                    default=Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "drone_splat" / "data")
    ap.add_argument("--scenes", nargs="+", default=["garden", "room"])
    ap.add_argument("--images", default="images_4", help="image folder to extract (images, images_2, images_4, ...)")
    a = ap.parse_args()
    raw = a.root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    z = raw / "360_v2.zip"
    subprocess.run(["curl", "-L", "-C", "-", "--retry", "5", "-o", str(z), URL], check=True)
    out = a.root / "m360"
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(z) as f:
        names = [n for n in f.namelist() if any(n.startswith(f"{s}/sparse/") or n.startswith(f"{s}/{a.images}/")
                                                 or n == f"{s}/poses_bounds.npy" for s in a.scenes)]
        f.extractall(out, names)
    for s in a.scenes:
        print(s, len(list((out / s / a.images).iterdir())), "images")


if __name__ == "__main__":
    main()
