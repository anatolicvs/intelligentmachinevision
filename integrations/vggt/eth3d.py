"""ETH3D training scenes as a test of cameras, depth and points (own code, Apache-2.0).

ETH3D (Schoeps et al., CVPR 2017; CC BY-NC-SA 4.0) has photos of 13 scenes, camera poses in metres and depth maps that
were rendered from a laser scan. The depth maps belong to the original photos with lens distortion. VGGT assumes a
pinhole camera, so this file uses the undistorted photos and moves the depth over to them:

    network pixel -> ray of the undistorted camera -> pixel of the original photo -> laser depth

The z-depth of a point does not change, because both photos share one camera pose.

    python -m integrations.vggt.eth3d fetch      # about 14 GB of archives, one scene at a time, deleted after use
    python -m integrations.vggt.eth3d check      # numbers of each prepared scene

Result for each scene, in $IMV_DATA/vggt/eth3d/SCENE:
    images/NNN.jpg   undistorted photos, 1600 pixels wide
    truth.npz        T_cw (n, 4, 4), K at 1600 pixels (OpenCV pixel centres), depth (n, h, 518) in metres, 0 = no value
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from real2sim2real.core import frames as F
from real2sim2real.plugins.poses_lingbot import network_intrinsics, network_size

SCENES = ("courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes", "playground",
          "relief", "relief_2", "terrace", "terrains")
URL = "https://www.eth3d.net/data/{scene}_dslr_{kind}.7z"
WIDTH = 1600


def root() -> Path:
    return Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")) / "vggt" / "eth3d"


def window_depth(depth: np.ndarray, uv: np.ndarray, radius: int = 4, max_spread: float = 0.03) -> np.ndarray:
    """Median laser depth in a window around each pixel position (OpenCV centres); 0 without a clear value.

    The laser points do not fill every pixel of a 24 megapixel photo. A window across an edge mixes two surfaces:
    then the depths differ by more than max_spread, and the pixel gets no value."""
    h, w = depth.shape
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inside = (u >= radius) & (u < w - radius) & (v >= radius) & (v < h - radius)
    out = np.zeros(len(uv))
    o = np.arange(-radius, radius + 1)
    win = depth[v[inside][:, None, None] + o[None, :, None], u[inside][:, None, None] + o[None, None, :]]
    win = np.sort(np.where(np.isfinite(win) & (win > 0), win, np.inf).reshape(len(win), -1), axis=1)  # no value: at the end
    count = np.isfinite(win).sum(1)
    lo, mid, hi = (win[np.arange(len(win)), np.round(q * np.maximum(count - 1, 0)).astype(int)] for q in (0.05, 0.5, 0.95))
    with np.errstate(invalid="ignore"):
        value = np.where((count >= 3) & (hi - lo < max_spread * mid), mid, 0.0)
    out[inside] = value
    return out


def _unpack(archive: Path, dest: Path, *patterns: str) -> None:
    subprocess.run(["7z", "x", "-y", f"-o{dest}", str(archive), *[f"-ir!{p}" for p in patterns]], check=True,
                   stdout=subprocess.DEVNULL)


def prepare(scene: str, base: Path) -> str:
    """Download one scene, write images/ and truth.npz, delete the archives."""
    import pycolmap
    from PIL import Image
    dest = base / scene
    if (dest / "truth.npz").exists():
        return f"{scene}: ready"
    work = base / "work" / scene
    work.mkdir(parents=True, exist_ok=True)
    for kind in ("undistorted", "jpg", "depth"):
        if (work / f"{kind}.done").exists():
            continue
        urllib.request.urlretrieve(URL.format(scene=scene, kind=kind), work / f"{kind}.7z")
        _unpack(work / f"{kind}.7z", work / kind, *(["*.txt"] if kind == "jpg" else ["*"]))
        (work / f"{kind}.7z").unlink()
        (work / f"{kind}.done").touch()
    models = {k: pycolmap.Reconstruction(str(next((work / k).rglob("cameras.txt")).parent)) for k in ("undistorted", "jpg")}
    photos = {p.name: p for p in (work / "undistorted").rglob("*") if p.suffix.lower() == ".jpg"}
    depths = {p.name: p for p in (work / "depth").rglob("*") if p.is_file()}
    original = {Path(m.name).name: m for m in models["jpg"].images.values()}
    views = sorted((Path(m.name).name, m) for m in models["undistorted"].images.values())
    shutil.rmtree(dest, ignore_errors=True)
    (dest / "images").mkdir(parents=True)
    T, Ks, D, names, sizes = [], [], [], [], []
    for name, view in views:
        if name not in depths or name not in original:
            continue
        cam, cam0 = models["undistorted"].cameras[view.camera_id], models["jpg"].cameras[original[name].camera_id]
        im = Image.open(photos[name]).convert("RGB")
        w, h = im.size
        # The undistorted photos of a scene differ by a pixel or two in height. All get the height of the first one.
        small = sizes[0] if sizes else (WIDTH, round(h * WIDTH / w))
        if abs(small[1] / (h * WIDTH / w) - 1) > 0.005:
            raise RuntimeError(f"{scene}: photos of different shapes, {name} has {w} x {h}")
        im.resize(small, Image.LANCZOS).save(dest / "images" / f"{len(T):03d}.jpg", quality=95)
        K = np.diag([small[0] / w, small[1] / h, 1.0]) @ np.asarray(cam.calibration_matrix(), float)
        K = F.convert_intrinsics(K, "colmap", "opencv")
        pose = view.cam_from_world() if callable(view.cam_from_world) else view.cam_from_world
        _, _, hn = network_size(*small)
        Kn = network_intrinsics(K, *small)
        v, u = np.mgrid[0:hn, 0:518].reshape(2, -1).astype(float)
        rays = np.stack([(u - Kn[0, 2]) / Kn[0, 0], (v - Kn[1, 2]) / Kn[1, 1], np.ones(u.size)], 1)
        uv = np.asarray(cam0.img_from_cam(rays), float) - 0.5  # COLMAP puts the first pixel centre at 0.5
        full = np.fromfile(depths[name], np.float32).reshape(cam0.height, cam0.width)
        D.append(window_depth(full, uv).reshape(hn, 518).astype(np.float32))
        T.append(np.vstack([pose.matrix(), [0, 0, 0, 1]]))
        Ks.append(K)
        names.append(name)
        sizes.append(small)
    np.savez_compressed(dest / "truth.npz", T_cw=np.array(T), K=np.array(Ks), depth=np.array(D), names=np.array(names))
    shutil.rmtree(work)
    return f"{scene}: {len(T)} photos {sizes[0]}, laser depth on {np.mean(np.array(D) > 0):.0%} of the pixels"


def load(scene: str, base: Path | None = None) -> dict:
    d = (base or root()) / scene
    z = np.load(d / "truth.npz")
    return {"scene": scene, "paths": sorted((d / "images").glob("*.jpg")), **{k: z[k] for k in ("T_cw", "K", "depth")}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["fetch", "check"])
    ap.add_argument("--scenes", nargs="+", default=list(SCENES))
    a = ap.parse_args()
    if a.step == "fetch":
        root().mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(5) as pool:
            for line in pool.map(prepare, a.scenes, [root()] * len(a.scenes)):
                print(line, flush=True)
        return
    for s in a.scenes:
        t = load(s)
        C = F.invert_rigid(t["T_cw"])[:, :3, 3]
        print(f"{s:14s} {len(t['paths']):3d} photos, depth {t['depth'].shape[1:]}, filled {np.mean(t['depth'] > 0):.0%}, "
              f"median {np.median(t['depth'][t['depth'] > 0]):.1f} m, camera spread {np.ptp(C, axis=0).max():.1f} m")


if __name__ == "__main__":
    main()
