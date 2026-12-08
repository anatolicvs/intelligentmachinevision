"""Download a small, fixed subset of the VR-NeRF Eyeful Tower dataset for the reproduction in README section 6.

Dataset: https://github.com/facebookresearch/EyefulTower (README "License": MIT since 11 Mar 2026; CC BY-NC 4.0
before). Public S3 bucket, no sign-up and no terms to accept. Scenes as in the AnySplat paper (arXiv 2505.23716v2,
appendix "Evaluation Setting", source L769): apartment, kitchen, raf_furnishedroom, workshop.

Images: `colmap/images_8` (undistorted pinhole images, 1/8 resolution). Camera centres and view directions for
the view selection: `cameras.json` (column-major world-to-camera matrix T).

View selection (the paper leaves it open: "either randomly or based on spatial distribution", L771):
for each seed, a random anchor image; the 72 images nearest to its camera centre among those that look within
45 degrees of its view direction, nearest first. The file names of the selection go to selection.json.

Usage (from the repository root, CPU, internet):
    $IMV_DATA/anysplat/venv/bin/python -m integrations.anysplat.fetch_eyeful --out $IMV_DATA/anysplat/eyeful
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

BUCKET = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/EyefulTower"
SCENES = ("apartment", "kitchen", "raf_furnishedroom", "workshop")
N_SELECT = 72
MAX_ANGLE_DEG = 45.0


def get(url: str, dst: Path, tries: int = 4) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    for k in range(tries):
        try:
            tmp = dst.with_suffix(dst.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                f.write(r.read())
            tmp.rename(dst)
            return
        except Exception:  # noqa: BLE001 - retry any network error
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def camera_table(cameras_json: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Image names, camera centres (N, 3) and view directions (N, 3) from the KRT file."""
    krt = json.loads(cameras_json.read_text())["KRT"]
    names, centres, dirs = [], [], []
    for c in krt:
        T = np.array(c["T"], float).reshape(4, 4).T  # column-major world-to-camera
        R, t = T[:3, :3], T[:3, 3]
        names.append(c["cameraId"].split("/")[-1])
        centres.append(-R.T @ t)
        dirs.append(R[2])  # camera +z axis in the world
    return names, np.array(centres), np.array(dirs)


def select(names, centres, dirs, seed: int, n: int = N_SELECT, max_angle: float = MAX_ANGLE_DEG) -> list[str]:
    rng = np.random.default_rng(seed)
    a = int(rng.integers(len(names)))
    cosang = dirs @ dirs[a]
    ok = np.nonzero(cosang >= np.cos(np.radians(max_angle)))[0]
    d = np.linalg.norm(centres[ok] - centres[a], axis=1)
    pick = ok[np.argsort(d, kind="stable")[:n]]
    return [names[i] for i in pick]  # nearest first


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", nargs="+", default=list(SCENES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    manifest = {"source": BUCKET, "license": "MIT (EyefulTower README, since 2026-03-11)", "files": {}}
    selection = {}
    jobs = []
    for s in a.scenes:
        cj = out / s / "cameras.json"
        get(f"{BUCKET}/{s}/cameras.json", cj)
        names, centres, dirs = camera_table(cj)
        selection[s] = {}
        for seed in a.seeds:
            sel = select(names, centres, dirs, seed)
            selection[s][str(seed)] = sel
            for n in sel:
                jobs.append((f"{BUCKET}/{s}/colmap/images_8/{n}.jpg", out / s / "images_8" / f"{n}.jpg"))
    jobs = sorted(set(jobs))
    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: get(*j), jobs))
    for _, p in jobs:
        manifest["files"][str(p.relative_to(out))] = sha256(p)
    for s in a.scenes:
        manifest["files"][f"{s}/cameras.json"] = sha256(out / s / "cameras.json")
    (out / "selection.json").write_text(json.dumps(selection, indent=1))
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(jobs)} images in {out}")


if __name__ == "__main__":
    main()
