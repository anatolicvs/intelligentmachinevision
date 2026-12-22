"""COLMAP scene folders for 3DGRUT and ArtiFixer: one shared pinhole camera, known poses, a start point cloud.

ArtiFixer's scene preparation accepts exactly one intrinsic calibration for all images
(`data_processing/prepare_colmap_artifixer_inputs.py:371-380` of nv-tlabs/ArtiFixer at 753543c), and 3DGRUT
starts from COLMAP `points3D.bin`. A phone capture or a camera rig has a K for each frame. This module maps
every image to one shared pinhole camera without moving the camera:

    pixel_source = K_source K_shared^-1 pixel_shared

The camera centre and rotation stay the same, so the pose stays exact. For pinhole models with square pixels
the map is a scale and a shift, so a resize of one box of the source image does it (PIL `resize(box=...)`,
Lanczos filter). The shared focal length is the smallest one for which every box lies inside its source image.

Pixel convention: COLMAP and PIL both put the centre of the top-left pixel at (0.5, 0.5).

Own code (Apache-2.0). Numpy and Pillow only, so it runs in the core environment, the gsplat environment and
the ArtiFixer container.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import colmap_bin as cb


@dataclass
class View:
    """One source image with its pinhole K (pixels of this image) and its camera_from_world (OpenCV axes)."""
    path: Path
    K: np.ndarray
    width: int
    height: int
    camera_from_world: np.ndarray
    name: str


def shared_focal(views: list[View], out_w: int, out_h: int) -> float:
    """Smallest focal length f (pixels of the shared image) for which each source box fits in its image.

    The shared camera has its principal point at the image centre (out_w / 2, out_h / 2). The edge x = 0 of the
    shared image maps to cx_i - (fx_i / f) out_w / 2 in source i; that value must be >= 0. The other three edges
    give the same kind of bound. Each bound has the form f >= fx_i * half / room.
    """
    hw, hh = out_w / 2.0, out_h / 2.0
    bounds = []
    for v in views:
        fx, fy, cx, cy = v.K[0, 0], v.K[1, 1], v.K[0, 2], v.K[1, 2]
        if min(cx, v.width - cx, cy, v.height - cy) <= 0:
            raise ValueError(f"{v.name}: principal point outside the image")
        bounds += [fx * hw / cx, fx * hw / (v.width - cx), fy * hh / cy, fy * hh / (v.height - cy)]
    return float(max(bounds))


def source_box(K: np.ndarray, f: float, out_w: int, out_h: int) -> tuple[float, float, float, float]:
    """Box (left, top, right, bottom) in source pixel edges that maps onto the whole shared image."""
    sx, sy = K[0, 0] / f, K[1, 1] / f
    x0 = K[0, 2] - sx * out_w / 2.0
    y0 = K[1, 2] - sy * out_h / 2.0
    return x0, y0, x0 + sx * out_w, y0 + sy * out_h


def shared_K(f: float, out_w: int, out_h: int) -> np.ndarray:
    return np.array([[f, 0.0, out_w / 2.0], [0.0, f, out_h / 2.0], [0.0, 0.0, 1.0]])


def resample(view: View, f: float, out_w: int, out_h: int):
    """The image of `view` as seen by the shared camera (a PIL image of out_w x out_h)."""
    from PIL import Image
    x0, y0, x1, y1 = source_box(view.K, f, out_w, out_h)
    # The tightest image edge lands on 0 or on the width up to rounding (1e-12 px); PIL rejects a box outside.
    box = (max(0.0, x0), max(0.0, y0), min(float(view.width), x1), min(float(view.height), y1))
    with Image.open(view.path) as im:
        im = im.convert("RGB")
        if (im.width, im.height) != (view.width, view.height):
            raise ValueError(f"{view.name}: image is {im.size}, K belongs to {(view.width, view.height)}")
        return im.resize((out_w, out_h), Image.LANCZOS, box=box)


def write_scene(dst: Path, views: list[View], out_w: int, out_h: int, xyz: np.ndarray | None = None,
                rgb: np.ndarray | None = None, f: float | None = None) -> dict:
    """Write dst/images/<name> and dst/sparse/0/{cameras,images,points3D}.bin in the order of `views`.

    Image ids follow the order (1, 2, ...); ArtiFixer and 3DGRUT keep the file order of images.bin.
    Returns the shared camera and the list of names.
    """
    dst = Path(dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "sparse/0").mkdir(parents=True, exist_ok=True)
    f = shared_focal(views, out_w, out_h) if f is None else f
    images = []
    for k, v in enumerate(views, start=1):
        resample(v, f, out_w, out_h).save(dst / "images" / v.name, quality=95)
        R, t = v.camera_from_world[:3, :3], v.camera_from_world[:3, 3]
        images.append(cb.Image(k, cb.rotmat_to_qvec(R), np.asarray(t, float), 1, v.name))
    cb.write_cameras(dst / "sparse/0/cameras.bin",
                     [cb.Camera(1, "PINHOLE", out_w, out_h, np.array([f, f, out_w / 2.0, out_h / 2.0]))])
    cb.write_images(dst / "sparse/0/images.bin", images)
    if xyz is not None:
        cb.write_points3d(dst / "sparse/0/points3D.bin", xyz, rgb if rgb is not None else np.full((len(xyz), 3), 128))
    info = {"width": out_w, "height": out_h, "f": f, "names": [v.name for v in views]}
    (dst / "shared_camera.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def project(K: np.ndarray, camera_from_world: np.ndarray, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (n, 2) and depth (n,) of world points in one pinhole camera."""
    Xc = np.asarray(xyz) @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
    z = Xc[:, 2]
    uv = (Xc[:, :2] / z[:, None]) * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    return uv, z


def points_from_depth(views: list[View], depths: list[np.ndarray], per_view: int, seed: int = 0):
    """Back-project `per_view` random valid depth pixels of each view (depth in metres, image size of view)."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    pts, cols = [], []
    for v, d in zip(views, depths):
        hh, ww = d.shape
        ok = np.flatnonzero(d.reshape(-1) > 0)
        pick = rng.choice(ok, size=min(per_view, len(ok)), replace=False)
        vv, uu = np.divmod(pick, ww)
        z = d.reshape(-1)[pick]
        K = v.K.copy()
        K[:2] *= np.array([[ww / v.width], [hh / v.height]])
        x = (uu + 0.5 - K[0, 2]) / K[0, 0] * z
        y = (vv + 0.5 - K[1, 2]) / K[1, 1] * z
        T_wc = np.linalg.inv(v.camera_from_world)
        pts.append(np.stack([x, y, z], 1) @ T_wc[:3, :3].T + T_wc[:3, 3])
        with Image.open(v.path) as im:
            arr = np.asarray(im.convert("RGB").resize((ww, hh)))
        cols.append(arr.reshape(-1, 3)[pick])
    return np.concatenate(pts), np.concatenate(cols)
