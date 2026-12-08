"""Disk sizes of the RT-1 submodule and of an RT-1 folder ($RT1_HOME), in bytes (ours). Standard library only.

    python3 -I integrations/robotics_transformer/disk_usage.py OUT_JSON [--submodule] [--rt1-home DIR] [--extra JSON]

Each size has two values. "apparent" is the sum of the file sizes (du -sb). "blocks" is the space on the file system
(du -s -B1), so it depends on the file system. Run from any folder; the JSON file holds no absolute path.

  --submodule     third_party/robotics_transformer: the files without .git, trained_checkpoints/, the git folder, its
                  Git LFS store, and the total
  --rt1-home DIR  the parts of an RT-1 folder of install_env.sh: venv, uv_python, uv_cache, t2r, downloads,
                  tfhub_cache, and their sum
  --extra JSON    more keys for the JSON file, for example the exit code and the wall time of an install
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SUBMODULE = REPO / "third_party" / "robotics_transformer"
RT1_PARTS = ("venv", "uv_python", "uv_cache", "t2r", "downloads", "tfhub_cache")


def du(path: Path, *options: str) -> dict:
    """Apparent size and file-system blocks of one path, in bytes."""
    def run(*flags: str) -> int:
        out = subprocess.run(["du", "-s", *flags, *options, str(path)], check=True, capture_output=True, text=True)
        return int(out.stdout.split()[0])

    return {"apparent": run("-b"), "blocks": run("-B1")}


def submodule_sizes() -> dict:
    git_dir = Path(subprocess.run(["git", "-C", str(SUBMODULE), "rev-parse", "--absolute-git-dir"], check=True,
                                  capture_output=True, text=True).stdout.strip())
    files = du(SUBMODULE, "--exclude=.git")
    git = du(git_dir)
    return {
        "path": str(SUBMODULE.relative_to(REPO)),
        "git_dir_inside_submodule": git_dir.parent == SUBMODULE,
        "files_without_git": files,
        "trained_checkpoints": du(SUBMODULE / "trained_checkpoints"),
        "git_dir": git,
        "git_lfs_store": du(git_dir / "lfs"),
        "total": {k: files[k] + git[k] for k in files},
    }


def rt1_home_sizes(home: Path) -> dict:
    parts = {name: du(home / name) for name in RT1_PARTS if (home / name).exists()}
    parts["sum_of_parts"] = {k: sum(p[k] for p in parts.values()) for k in ("apparent", "blocks")}
    return parts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--submodule", action="store_true")
    ap.add_argument("--rt1-home", type=Path)
    ap.add_argument("--extra", default="{}")
    args = ap.parse_args()
    result = {"date": datetime.date.today().isoformat(), "unit": "bytes",
              "command": "du -s -b (apparent) and du -s -B1 (blocks)"}
    if args.submodule:
        result["submodule"] = submodule_sizes()
    if args.rt1_home:
        result["rt1_home"] = rt1_home_sizes(args.rt1_home)
    result.update(json.loads(args.extra))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for section in ("submodule", "rt1_home"):
        for name, size in result.get(section, {}).items():
            if isinstance(size, dict):
                print(f"[rt1_du] {section} {name}: {size['apparent'] / 1e9:.2f} GB apparent, {size['blocks'] / 1e9:.2f} GB blocks")


if __name__ == "__main__":
    main()
