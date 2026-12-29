"""Download the released assets and policies of Real2Sim-Eval at pinned revisions, and lay them out for the simulator.

Every file goes to $R2SE/hf/<repo>/ (R2SE defaults to $IMV_DATA/real2sim_eval). Then the script builds the folder
layout that the upstream code reads (log/gs/scans, log/phystwin/<object>, log/policy_checkpoints/<name>/...) as
symbolic links, and writes $R2SE/MANIFEST.json with the SHA-256 of each downloaded file.

    python -m real2sim2real.softbody_eval.fetch --set rope      # rope routing: assets + ACT checkpoints
    python -m real2sim2real.softbody_eval.fetch --set pusht     # T-block pushing: assets + DP checkpoints
    python -m real2sim2real.softbody_eval.fetch --verify        # recompute the hashes, compare with MANIFEST.json

All repositories of the collection shashuo0104/real-to-sim-policy-eval carry the MIT license on their cards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import zipfile

OWNER = "shashuo0104"

# Hub commit of each repository on 2026-12-19. A new upload upstream does not change what this script fetches.
REVISIONS = {
    "gs-scans": "cf85a25d8ed72cafeb290ef67cae8c44fcd90782",
    "phystwin-rope": "1da9f916df2074b0cd8c61899af22b1df86ed499",
    "phystwin-T-block": "25cea998cbde8957e766d7a49b28d72d4fb14e97",
    "phystwin-toy": "b0e359b3bfc7f21047a0533454b04d9a705ab99f",
    "act-insert-rope": "3f1677d531dca96da69af2fe503962a8fb6f5822",
    "dp-insert-rope": "7b90fffedc860d3f60d692e700b8c1ed3de5a04a",
    "pi0-insert-rope": "e0a9bb01ae142faed31bd4a7cc0a939f721e40fc",
    "svla-insert-rope": "b6eca554d3f9c3712d1303e1f56d2f0e9a4f5a3a",
    "act-pusht": "83ebfe795dc05ecf493aa202734ddd73e835bb3f",
    "dp-pusht": "6dabae13029d1fc03783d45421c1821f122f7c2a",
    "pi0-pusht": "c1d20fb7d35c8d532f72c6bf9d8b8d817dae6401",
    "svla-pusht": "f223290ea68ac5f7c1ca0733b71d8ad46342b3cd",
    "act-pack-sloth": "21addda8cafd7e48a1489a392ee5c44a43c587ab",
    "dp-pack-sloth": "e6517019c49b23143b315153fecfea6fb2a39c4e",
    "pi0-pack-sloth": "368a88ec59427a1d7f9395e5593e11b4f44d355d",
    "svla-pack-sloth": "03af8a13078a28aaeb682e8cae8c95d2ba7260b5",
}

# PhysTwin twin: (repository, folder name the upstream configs expect, case name).
TWINS = {"rope": ("phystwin-rope", "rope", "rope_0001"), "pusht": ("phystwin-T-block", "T", "T_0001"),
         "sloth": ("phystwin-toy", "sloth", "sloth_0001")}

# The checkpoints of Figure 4 of the paper (training iteration of each point), LeRobot layout checkpoints/<step>.
CHECKPOINTS = {
    "rope": ("act-insert-rope", ["000300", "000500", "000700", "001000", "004000", "007000"]),
    "pusht": ("dp-pusht", ["001000", "003000", "005000", "007000"]),
}


def r2se_root() -> pathlib.Path:
    base = os.environ.get("IMV_DATA", str(pathlib.Path.home() / "imv_data"))
    return pathlib.Path(os.environ.get("R2SE", os.path.join(base, "real2sim_eval")))


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def link(src: pathlib.Path, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return
        dst.unlink()
    dst.symlink_to(src)


def download(repo: str, patterns: list[str], root: pathlib.Path) -> pathlib.Path:
    from huggingface_hub import snapshot_download

    out = root / "hf" / repo
    snapshot_download(f"{OWNER}/{repo}", revision=REVISIONS[repo], allow_patterns=patterns, local_dir=out)
    return out


def fetch(task: str, root: pathlib.Path) -> list[pathlib.Path]:
    files = []
    scans = download("gs-scans", ["gs_scans.zip", "README.md"], root)
    files.append(scans / "gs_scans.zip")
    target = root / "log" / "gs" / "scans"
    if not (root / "log" / "gs" / ".unzipped").exists():
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(scans / "gs_scans.zip") as z:
            z.extractall(target)
        # The archive may hold one top folder; the configs read log/gs/scans/<scene>/.
        inner = [p for p in target.iterdir() if p.is_dir()]
        if len(inner) == 1 and not (target / "rope").exists() and (inner[0] / "rope").exists():
            for p in inner[0].iterdir():
                p.rename(target / p.name)
            inner[0].rmdir()
        (root / "log" / "gs" / ".unzipped").write_text(REVISIONS["gs-scans"] + "\n")
    repo, folder, _case = TWINS[task]
    twin = download(repo, ["data/**", "experiments/**", "experiments_optimization/**"], root)
    files += [p for p in twin.rglob("*") if p.is_file() and ".cache" not in p.parts]
    link(twin, root / "log" / "phystwin" / folder)
    repo, steps = CHECKPOINTS[task]
    policy = download(repo, [f"checkpoints/{s}/pretrained_model/*" for s in steps], root)
    for s in steps:
        d = policy / "checkpoints" / s / "pretrained_model"
        files += sorted(p for p in d.iterdir() if p.is_file())
        # LeRobot loads <checkpoint>/pretrained_model; the upstream scripts pass checkpoints/<step>.
        link(d, root / "log" / "policy_checkpoints" / repo / "checkpoints" / s / "pretrained_model")
    return files


def write_manifest(root: pathlib.Path, files: list[pathlib.Path]) -> dict:
    path = root / "MANIFEST.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"revisions": REVISIONS, "files": {}}
    manifest["revisions"] = REVISIONS
    for p in files:
        manifest["files"][str(p.relative_to(root))] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


def verify(root: pathlib.Path) -> int:
    manifest = json.loads((root / "MANIFEST.json").read_text())
    bad = [k for k, v in manifest["files"].items() if sha256(root / k) != v["sha256"]]
    print(f"{len(manifest['files']) - len(bad)} of {len(manifest['files'])} files match MANIFEST.json")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=sorted(CHECKPOINTS), action="append", default=[])
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    root = r2se_root()
    if args.verify:
        return verify(root)
    files = []
    for task in args.set or sorted(CHECKPOINTS):
        files += fetch(task, root)
    m = write_manifest(root, files)
    print(f"{len(files)} files fetched, {len(m['files'])} in MANIFEST.json under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
