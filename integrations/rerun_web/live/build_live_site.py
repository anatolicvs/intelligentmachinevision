"""Build the live page folder (ours): live/site/index.html plus the pinned Rerun web viewer 0.37.1.

  python -m integrations.rerun_web.live.build_live_site --out $IMV_DATA/rerun_web/live_site

The viewer files come from build_site.viewer_files: the npm package @rerun-io/web-viewer 0.37.1, checked against
the SHA-512 that the npm registry publishes. backend.py serves the folder (--site). Standard library only.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys

from integrations.rerun_web import build_site

HERE = pathlib.Path(__file__).resolve().parent


def build(out: pathlib.Path, cache: pathlib.Path) -> pathlib.Path:
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "site" / "index.html", out / "index.html")
    viewer = out / "viewer"
    viewer.mkdir(exist_ok=True)
    for name in build_site.VIEWER["files"]:
        shutil.copyfile(build_site.viewer_files(cache) / name, viewer / name)
    build_site.check_glue_import((viewer / "index.js").read_text())
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    data = pathlib.Path(os.environ.get("IMV_DATA") or pathlib.Path.home() / "imv_data") / "rerun_web"
    parser.add_argument("--out", type=pathlib.Path, default=data / "live_site")
    parser.add_argument("--cache", type=pathlib.Path, default=data / "npm")
    args = parser.parse_args()
    out = build(args.out, args.cache)
    print(f"[build_live_site] {out}: index.html and viewer {build_site.VIEWER['version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
