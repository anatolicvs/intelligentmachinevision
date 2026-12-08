"""Build the static episode page (option B): our page, the pinned viewer package and an episode list (ours).

  python -m integrations.rerun_web.build_site --manifest RRD_DIR/episodes.json --out SITE_DIR \
      [--base https://huggingface.co/datasets/OWNER/so101-rerun-episodes/resolve/main/] [--copy-rrd]

The output folder holds:
  index.html      site/index.html of this folder
  episodes.json   the episodes in a fixed order, each with the URL of its .rrd file
  viewer/         index.js, re_viewer.js, re_viewer_bg.wasm of @rerun-io/web-viewer 0.37.1 (npm, MIT)
  episodes/       the .rrd files, only with --copy-rrd (then the base URL is "episodes/")

The script downloads the npm package one time into a cache and checks its SHA-512 against the value that the
npm registry publishes for 0.37.1. Standard library only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import pathlib
import shutil
import sys
import tarfile
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
VIEWER = {
    "version": "0.37.1",
    "tarball": "https://registry.npmjs.org/@rerun-io/web-viewer/-/web-viewer-0.37.1.tgz",
    # "integrity" of https://registry.npmjs.org/@rerun-io/web-viewer (versions -> 0.37.1 -> dist), 2026-12-08
    "integrity": "sha512-po+PoR60eb9O9lexMdFUlgNnfvtohuKeBlPCWQI/6I9XU9tQZpcptQb6R4ZKsXPntnSQEZrFAtGVqlI74+wUPQ==",
    "files": ("index.js", "re_viewer.js", "re_viewer_bg.wasm", "package.json", "README.md"),
}
# Order of the groups on the page: the expert first, then the VLA checkpoints.
POLICY_ORDER = ("expert", "so101_state_centered", "so101_state", "so101_vision")


def integrity(data: bytes) -> str:
    """The npm integrity string (Subresource Integrity format) of a tarball."""
    return "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()


def viewer_files(cache: pathlib.Path) -> pathlib.Path:
    """The flat files of the pinned npm package, downloaded and checked one time."""
    target = cache / f"web-viewer-{VIEWER['version']}"
    if all((target / f).is_file() for f in VIEWER["files"]):
        return target
    tgz = cache / f"web-viewer-{VIEWER['version']}.tgz"
    if not tgz.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(VIEWER["tarball"], timeout=300) as response:
            tgz.write_bytes(response.read())
    data = tgz.read_bytes()
    if integrity(data) != VIEWER["integrity"]:
        raise SystemExit(f"[build_site] integrity mismatch for {tgz}: {integrity(data)}")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for name in VIEWER["files"]:
            member = tar.getmember(f"package/{name}")
            (target / name).write_bytes(tar.extractfile(member).read())
    return target


# index.js imports its glue code by this specifier. site/index.html maps it with an import map.
GLUE_IMPORT = 'import("./re_viewer")'


def check_glue_import(index_js: str) -> None:
    """Stop if a new package version loads its glue code in another way: then the import map is wrong."""
    if GLUE_IMPORT not in index_js:
        raise SystemExit(f"[build_site] {GLUE_IMPORT} not in viewer/index.js: update the import map in site/index.html")


def sort_key(e: dict) -> tuple:
    p = e["policy"]
    rank = POLICY_ORDER.index(p) if p in POLICY_ORDER else len(POLICY_ORDER)
    return (rank, e.get("instruction_set") or "", e["goal"], e["seed"])


def episode_list(manifest: dict, base: str) -> list[dict]:
    """Episodes of write_rrd.py's manifest, sorted, each with `url` = base + file name."""
    keep = ("rrd", "bytes", "policy", "policy_label", "goal", "seed", "success", "nearest", "dist_to_goal",
            "instruction", "instruction_set")
    out = []
    for e in sorted(manifest["episodes"], key=sort_key):
        row = {k: e.get(k) for k in keep}
        row["url"] = base + e["rrd"]
        out.append(row)
    return out


def build(manifest_path: pathlib.Path, out: pathlib.Path, base: str, copy_rrd: bool, cache: pathlib.Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("rerun_sdk") != VIEWER["version"]:
        raise SystemExit(f"[build_site] the files come from rerun-sdk {manifest.get('rerun_sdk')}, "
                         f"the page pins viewer {VIEWER['version']}")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "site" / "index.html", out / "index.html")
    viewer_dir = out / "viewer"
    viewer_dir.mkdir(exist_ok=True)
    for name in VIEWER["files"]:
        shutil.copyfile(viewer_files(cache) / name, viewer_dir / name)
    check_glue_import((viewer_dir / "index.js").read_text())
    if copy_rrd:
        base = "episodes/"
        (out / "episodes").mkdir(exist_ok=True)
        for e in manifest["episodes"]:
            shutil.copyfile(manifest_path.parent / e["rrd"], out / "episodes" / e["rrd"])
    episodes = episode_list(manifest, base)
    (out / "episodes.json").write_text(json.dumps({"viewer_version": VIEWER["version"], "episodes": episodes},
                                                  indent=1) + "\n")
    return {"out": str(out), "episodes": len(episodes), "base": base}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=pathlib.Path, required=True, help="episodes.json of write_rrd.py")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--base", default="episodes/", help="URL prefix of the .rrd files")
    parser.add_argument("--copy-rrd", action="store_true", help="copy the .rrd files into OUT/episodes/")
    parser.add_argument("--cache", type=pathlib.Path,
                        default=pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache"))
                        / "rerun-web-viewer-npm")
    args = parser.parse_args()
    print(json.dumps(build(args.manifest, args.out, args.base, args.copy_rrd, args.cache)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
